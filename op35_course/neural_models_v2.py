"""PyTorch model definitions and input adapters for the study."""

import io
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from op35_course import categorical_encoding_v2 as categorical_encoding
from op35_course.neural_models import _stats, auxiliary_summaries, history_features
from op35_course.physiology_encoding_v3 import (
    DAILY,
    LEAN,
    LEGACY,
    encoding_for_manifest,
)

FORBIDDEN_CONTEXT = {
    "mrn_key",
    "mrn",
    "visit_id",
    "split_set",
    "chemo_date",
    "observed_dashboard_event",
    "target",
    "label",
    "outcome",
    "days_to_acute_source",
    "acute_instant_source",
    "acute_csn",
    "total_future_cycles",
    "pfs",
    "os",
    "chemo_csn",
}


def validate_manifest(manifest):
    encoding_for_manifest(manifest)
    for key in (
        "feature_names",
        "context_numeric",
        "context_categorical",
        "preprocessing_contract",
    ):
        if key not in manifest:
            raise ValueError("Missing v2 manifest field: " + key)
    categorical_encoding.encoding_spec(manifest)
    names = manifest["feature_names"]
    context = manifest["context_numeric"] + manifest["context_categorical"]
    if not names or len(names) != len(set(names)) or len(context) != len(set(context)):
        raise ValueError("Empty or duplicated feature declarations")
    forbidden = (
        FORBIDDEN_CONTEXT
        | set(manifest.get("provenance_columns", []))
        | set(manifest.get("provenance_fields", []))
        | set(manifest.get("disallowed_inputs", []))
    )
    if set(context) & forbidden or any("future" in name.lower() for name in context):
        raise ValueError(
            "Identifier, target, future information, or provenance declared as predictor"
        )
    if encoding_for_manifest(manifest) == DAILY:
        from op35_course.daily_encoding_v5 import validate_daily_manifest_v5

        validate_daily_manifest_v5(manifest)


def numeric_deltas(mask):
    """Daily GRU-D delta: time since previous available numeric observation before t."""
    delta = np.zeros(mask.shape, dtype=np.float32)
    for day in range(1, mask.shape[1]):
        delta[:, day] = 1 + (1 - mask[:, day - 1]) * delta[:, day - 1]
    return delta


def combined_history_features(raw, auxiliary, delta):
    current, summary = history_features(raw)
    status = np.concatenate((auxiliary, delta / (raw.shape[1] + 1)), axis=2)
    return np.concatenate((current, status[:, -1]), axis=1), np.concatenate(
        (summary, auxiliary_summaries(status)), axis=1
    )


class PreprocessorV2:
    """Fit numerical references, vocabularies and optional note scaling only in train."""

    def fit(
        self,
        raw,
        auxiliary,
        numeric,
        categorical,
        train,
        manifest,
        note_embeddings=None,
        note_present=None,
    ):
        validate_manifest(manifest)
        if encoding_for_manifest(manifest) == DAILY:
            raise ValueError(
                "Daily preprocessing requires the exact TRAIN streaming fit"
            )
        train = np.asarray(train, dtype=bool)
        if not train.any():
            raise ValueError("No training rows")
        self.manifest = json.loads(json.dumps(manifest))
        if categorical_encoding.encoding_spec(manifest) is None:
            self.vocabularies = [
                sorted(
                    {
                        str(v)
                        for v in categorical[train, j]
                        if v is not None and str(v) not in ("", "nan", "<NA>")
                    }
                )
                for j in range(categorical.shape[1])
            ]
        else:
            categories = [set() for _ in manifest["context_categorical"]]
            categorical_encoding.accumulate(categories, categorical[train], manifest)
            self.vocabularies = [sorted(values) for values in categories]
            self.categorical_layout = categorical_encoding.layout(
                manifest, self.vocabularies
            )
        self.lab_median, self.lab_scale = _stats(raw[train].reshape(-1, raw.shape[-1]))
        observed = raw[train].reshape(-1, raw.shape[-1])
        self.lab_mean = np.array(
            [
                np.mean(column[np.isfinite(column)])
                if np.isfinite(column).any()
                else self.lab_median[i]
                for i, column in enumerate(observed.T)
            ]
        )
        self.numeric_median, self.numeric_scale = _stats(numeric[train])
        if encoding_for_manifest(manifest) == LEAN:
            # Values are already standardized; masks, scaled gaps and never
            # indicators have fixed meanings. No cross-day summary fit is used.
            self.current_median = self.current_scale = np.empty(0, dtype=np.float64)
            self.summary_median = self.summary_scale = np.empty(0, dtype=np.float64)
        else:
            delta = numeric_deltas(np.isfinite(raw).astype(np.float32))
            current, summary = combined_history_features(raw, auxiliary, delta)
            self.current_median, self.current_scale = _stats(current[train])
            self.summary_median, self.summary_scale = _stats(summary[train])
        self.note_mean = self.note_scale = np.empty(0, dtype=np.float32)
        if note_embeddings is not None:
            note_present = np.asarray(note_present, dtype=bool)
            fitting = note_embeddings[train & note_present]
            self.note_mean, self.note_scale = (
                _stats(fitting)
                if len(fitting)
                else (
                    np.zeros(note_embeddings.shape[1]),
                    np.ones(note_embeddings.shape[1]),
                )
            )
        return self

    @staticmethod
    def scale(x, center, scale):
        missing = ~np.isfinite(x)
        return np.concatenate(
            ((np.where(missing, center, x) - center) / scale, missing), axis=1
        ).astype(np.float32)

    def transform(
        self,
        raw,
        auxiliary,
        numeric,
        categorical,
        note_embeddings=None,
        note_present=None,
    ):
        if encoding_for_manifest(self.manifest) == DAILY:
            raise ValueError("Daily state must use DailyPreprocessorV5")
        n, t, f = raw.shape
        if (
            f != len(self.manifest["feature_names"])
            or numeric.shape[1] != len(self.manifest["context_numeric"])
            or categorical.shape[1] != len(self.manifest["context_categorical"])
        ):
            raise ValueError("Arrays differ from declared manifest dimensions")
        if not np.isfinite(auxiliary).all():
            raise ValueError(
                "Auxiliary channels must be finite and fixed-normalized upstream"
            )
        mask = np.isfinite(raw).astype(np.float32)
        delta = numeric_deltas(mask)
        observed_z = np.where(mask, (raw - self.lab_median) / self.lab_scale, 0).astype(
            np.float32
        )
        filled = observed_z.copy()
        previous = np.zeros((n, f), dtype=np.float32)
        for day in range(t):
            previous = np.where(mask[:, day], filled[:, day], previous)
            filled[:, day] = previous
        context_parts = [self.scale(numeric, self.numeric_median, self.numeric_scale)]
        if categorical_encoding.encoding_spec(self.manifest) is None:
            for j, vocabulary in enumerate(self.vocabularies):
                mapping = {value: i + 1 for i, value in enumerate(vocabulary)}
                codes = [mapping.get(str(value), 0) for value in categorical[:, j]]
                context_parts.append(
                    np.eye(len(vocabulary) + 1, dtype=np.float32)[codes]
                )
        else:
            context_parts.extend(
                categorical_encoding.transform(
                    categorical,
                    self.manifest,
                    self.vocabularies,
                    self.categorical_layout,
                )
            )
        context = np.concatenate(context_parts, axis=1)
        notes = np.empty((n, 0), dtype=np.float32)
        if note_embeddings is not None:
            if note_embeddings.shape != (n, 1536) or len(self.note_mean) != 1536:
                raise ValueError(
                    "Optional note embeddings must have dimension 1536 and fitted references"
                )
            present = np.asarray(note_present, dtype=bool)
            if not np.isfinite(note_embeddings[present]).all():
                raise ValueError("Present note vectors must be entirely finite")
            normalized = np.zeros_like(note_embeddings, dtype=np.float32)
            normalized[present] = (
                note_embeddings[present] - self.note_mean
            ) / self.note_scale
            notes = np.concatenate(
                (normalized, present[:, None].astype(np.float32)), axis=1
            )
        if encoding_for_manifest(self.manifest) == LEAN:
            # Never usable is cumulative within this eligible history window:
            # it switches off at the first usable measurement, not one bin later.
            never = (np.cumsum(mask, axis=1) == 0).astype(np.float32)
            trajectory = np.concatenate(
                (filled, mask, delta / (t + 1), never), axis=2
            ).astype(np.float32)
            return dict(
                observed=observed_z,
                mask=mask,
                delta=delta,
                auxiliary=never,
                context=context.astype(np.float32),
                notes=notes,
                trajectory=trajectory,
                current=np.concatenate((context, trajectory[:, -1]), axis=1).astype(
                    np.float32
                ),
            )
        current, summary = combined_history_features(raw, auxiliary, delta)
        return dict(
            observed=observed_z,
            mask=mask,
            delta=delta,
            auxiliary=auxiliary.astype(np.float32),
            context=context.astype(np.float32),
            notes=notes,
            trajectory=np.concatenate(
                (filled, mask, delta / (t + 1), auxiliary), axis=2
            ).astype(np.float32),
            current=np.concatenate(
                (context, self.scale(current, self.current_median, self.current_scale)),
                axis=1,
            ),
            summary=np.concatenate(
                (context, self.scale(summary, self.summary_median, self.summary_scale)),
                axis=1,
            ),
        )

    def state(self):
        state = {
            "manifest": self.manifest,
            "vocabularies": self.vocabularies,
            "arrays": {
                name: value.tolist()
                for name, value in vars(self).items()
                if isinstance(value, np.ndarray)
            },
        }
        if categorical_encoding.encoding_spec(self.manifest) is not None:
            expected = categorical_encoding.layout(self.manifest, self.vocabularies)
            if self.categorical_layout != expected:
                raise ValueError("Categorical layout differs from saved state contract")
            state["categorical_layout"] = expected
        return state

    @classmethod
    def from_state(cls, state):
        if encoding_for_manifest(state["manifest"]) == DAILY:
            from op35_course.daily_encoding_v5 import DailyPreprocessorV5

            return DailyPreprocessorV5.from_state(state)
        obj = cls()
        obj.manifest, obj.vocabularies = state["manifest"], state["vocabularies"]
        validate_manifest(obj.manifest)
        if categorical_encoding.encoding_spec(obj.manifest) is not None:
            expected = categorical_encoding.layout(obj.manifest, obj.vocabularies)
            if state.get("categorical_layout") != expected:
                raise ValueError("Missing or inconsistent saved categorical layout")
            obj.categorical_layout = expected
        elif "categorical_layout" in state:
            raise ValueError("Member layout supplied for legacy manifest")
        for name, value in state["arrays"].items():
            setattr(obj, name, np.asarray(value))
        return obj


class GRUDCell(nn.Module):
    """GRU cell with learned input and hidden-state decay."""

    def __init__(self, features, auxiliary_dim, hidden):
        super().__init__()
        self.input_decay_weight = nn.Parameter(torch.full((features,), 0.1))
        self.input_decay_bias = nn.Parameter(torch.zeros(features))
        self.hidden_decay = nn.Linear(features, hidden)
        self.gate_input = nn.Linear(3 * features + auxiliary_dim, 2 * hidden)
        self.gate_hidden = nn.Linear(hidden, 2 * hidden, bias=False)
        self.candidate_input = nn.Linear(3 * features + auxiliary_dim, hidden)
        self.candidate_hidden = nn.Linear(hidden, hidden, bias=False)

    def forward(
        self,
        observed,
        mask,
        delta,
        auxiliary,
        last_observed,
        mean,
        hidden,
        time_scale,
        *,
        hidden_delta=None,
    ):
        gamma_x = torch.exp(
            -torch.relu(delta * self.input_decay_weight + self.input_decay_bias)
        )
        gamma_h = torch.exp(
            -torch.relu(
                self.hidden_decay(delta if hidden_delta is None else hidden_delta)
            )
        )
        imputed = mask * observed + (1 - mask) * (
            gamma_x * last_observed + (1 - gamma_x) * mean
        )
        decayed_hidden = gamma_h * hidden
        inputs = torch.cat((imputed, mask, delta / time_scale, auxiliary), dim=1)
        reset, update = torch.sigmoid(
            self.gate_input(inputs) + self.gate_hidden(decayed_hidden)
        ).chunk(2, dim=1)
        candidate = torch.tanh(
            self.candidate_input(inputs) + self.candidate_hidden(reset * decayed_hidden)
        )
        result = (1 - update) * decayed_hidden + update * candidate
        return result, imputed, gamma_x, gamma_h


@dataclass(frozen=True)
class ModelConfigV2:
    architecture: str
    features: int
    auxiliary_dim: int
    context_dim: int
    tabular_dim: int
    trajectory_dim: int
    hidden: int = 32
    layers: int = 1
    dropout: float = 0.1
    context_hidden: int = 16
    notes_dim: int = 0
    note_hidden: int = 32
    tabm_k: int = 8
    tabm_width: int = 64
    tabm_blocks: int = 2
    mlp_fusion: str = "legacy_joint"
    history_steps: int = 60
    dropout_placement: str = "legacy"
    physiology_encoding: str = LEGACY


class RiskModelV2(nn.Module):
    def __init__(self, config, feature_mean=None):
        super().__init__()
        self.config = config
        name = config.architecture
        if config.physiology_encoding not in (LEGACY, LEAN, DAILY):
            raise ValueError("Explicit supported model physiology encoding required")
        daily_extensions = ("current_plus_history_summary_mlp", "transformer")
        if name in daily_extensions and (
            config.physiology_encoding != DAILY
            or config.hidden != 32
            or config.context_hidden != 16
            or config.layers != 1
            or config.dropout_placement != "matched_branch_outputs"
        ):
            raise ValueError(
                "Daily extensions require the frozen one-layer, matched context geometry"
            )
        if config.physiology_encoding == DAILY:
            if (
                config.features != 29
                or config.trajectory_dim != 261
                or config.history_steps != 60
                or config.context_dim < 1
                or config.notes_dim
                or name
                not in (
                    "context_only_mlp",
                    "current_mlp",
                    "full_history_mlp",
                    "gru",
                    "lstm",
                    "rnn",
                    "tabm",
                    "grud",
                    *daily_extensions,
                )
            ):
                raise ValueError(
                    "Daily encoding requires a supported model and the frozen physiology geometry"
                )
            if name == "tabm":
                if config.tabular_dim != config.context_dim + config.trajectory_dim:
                    raise ValueError("Daily TabM requires the full latest-state vector")
            elif config.mlp_fusion != "matched_context":
                raise ValueError("Daily models require the matched context design")
        if config.mlp_fusion not in ("legacy_joint", "matched_context"):
            raise ValueError("Explicit supported MLP fusion required")
        if config.dropout_placement not in ("legacy", "matched_branch_outputs"):
            raise ValueError("Explicit supported dropout placement required")
        matched_dropout = config.dropout_placement == "matched_branch_outputs"
        if matched_dropout and (
            name == "tabm"
            or (
                name in ("current_mlp", "summary_mlp")
                and config.mlp_fusion != "matched_context"
            )
        ):
            raise ValueError(
                "Matched branch dropout requires separate physiology/context encoders"
            )

        def context_encoder():
            layers = [nn.Linear(config.context_dim, config.context_hidden), nn.ReLU()]
            if matched_dropout:
                layers.append(nn.Dropout(config.dropout))
            return nn.Sequential(*layers)

        if name == "context_only_mlp":
            if (
                config.physiology_encoding != DAILY
                or config.hidden != 32
                or config.context_hidden != 16
            ):
                raise ValueError(
                    "Context-only ablation requires 16 context units and a 32-unit zero physiology representation"
                )
            self.context = context_encoder()
            size = config.hidden + config.context_hidden
        elif name == "tabm":
            try:
                from tabm import TabM
            except ImportError as error:
                raise RuntimeError(
                    "Official tabm package required; no substitute architecture is used"
                ) from error
            self.tabular = TabM.make(
                n_num_features=config.tabular_dim,
                d_out=1,
                k=config.tabm_k,
                d_block=config.tabm_width,
                n_blocks=config.tabm_blocks,
                dropout=config.dropout,
            )
            return
        elif name == "full_history_mlp":
            if (
                config.mlp_fusion != "matched_context"
                or type(config.history_steps) is not int
                or config.history_steps <= 0
            ):
                raise ValueError(
                    "Full-history MLP requires explicit matched context and positive history length"
                )
            self.tabular = nn.Sequential(
                nn.Linear(config.history_steps * config.trajectory_dim, config.hidden),
                nn.ReLU(),
                nn.Dropout(config.dropout),
            )
            self.context = context_encoder()
            size = config.hidden + config.context_hidden
        elif name in ("current_mlp", "summary_mlp", "current_plus_history_summary_mlp"):
            if name == "current_plus_history_summary_mlp":
                from op35_course.daily_history_summary import HISTORY_SUMMARY_WIDTH

                if (
                    config.tabular_dim
                    != config.context_dim
                    + config.trajectory_dim
                    + HISTORY_SUMMARY_WIDTH
                ):
                    raise ValueError(
                        "Summary MLP requires the original latest-state input plus six blocks"
                    )
            matched = config.mlp_fusion == "matched_context"
            if matched and not 0 < config.context_dim < config.tabular_dim:
                raise ValueError(
                    "Matched MLP requires context prefix and nonempty physiology descriptor tail"
                )
            width = (
                config.tabular_dim - config.context_dim
                if matched
                else config.tabular_dim
            )
            self.tabular = nn.Sequential(
                nn.Linear(width, config.hidden), nn.ReLU(), nn.Dropout(config.dropout)
            )
            size = config.hidden
            if matched:
                self.context = context_encoder()
                size += config.context_hidden
        else:
            if name == "grud":
                if config.layers != 1:
                    raise ValueError(
                        "This GRU-D implementation supports one recurrent layer"
                    )
                if config.physiology_encoding == DAILY and (
                    config.auxiliary_dim != 232 or feature_mean is None
                ):
                    raise ValueError(
                        "Daily GRU-D requires all auxiliaries and the frozen scaled TRAIN mean"
                    )
                self.recurrent = GRUDCell(
                    config.features, config.auxiliary_dim, config.hidden
                )
                mean = (
                    torch.zeros(config.features)
                    if feature_mean is None
                    else torch.tensor(feature_mean, dtype=torch.float32)
                )
                if config.physiology_encoding == DAILY and (
                    mean.shape != (config.features,) or not torch.isfinite(mean).all()
                ):
                    raise ValueError(
                        "Daily GRU-D requires one finite scaled TRAIN mean per variable"
                    )
                self.register_buffer("feature_mean", mean)
            elif name == "transformer":
                from op35_course.daily_transformer_encoder import (
                    DailyTransformerEncoder,
                )

                self.recurrent = DailyTransformerEncoder()
            elif name in ("gru", "lstm", "rnn"):
                self.recurrent = {"gru": nn.GRU, "lstm": nn.LSTM, "rnn": nn.RNN}[name](
                    config.trajectory_dim,
                    config.hidden,
                    num_layers=config.layers,
                    batch_first=True,
                    dropout=config.dropout if config.layers > 1 else 0.0,
                )
            else:
                raise ValueError("Unsupported architecture")
            self.context = context_encoder()
            if matched_dropout:
                # Apply once to the final physiology representation, after
                # sequence processing, never inside recurrent transitions.
                self.physiology_output_dropout = nn.Dropout(config.dropout)
            size = config.hidden + config.context_hidden
        if config.notes_dim:
            if name != "gru":
                raise ValueError("The prespecified note ablation is limited to GRU")
            self.note = nn.Sequential(
                nn.Linear(config.notes_dim, config.note_hidden), nn.ReLU()
            )
            size += config.note_hidden
        self.head = nn.Sequential(
            nn.Linear(size, 16), nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(16, 1)
        )

    def forward(self, batch):
        name = self.config.architecture
        constructed = None
        if self.config.physiology_encoding == DAILY and name != "tabm":
            context = batch["context"]
            if context.ndim != 2 or context.shape[1] != self.config.context_dim:
                raise ValueError("Daily shared context dimensions changed")
            constructed = context[:, -1:]
            if not torch.all((constructed == 0) | (constructed == 1)):
                raise ValueError(
                    "Unscaled binary construction flag must be last context input"
                )
        if name == "tabm":
            feature_set = (
                "current" if self.config.physiology_encoding == DAILY else "summary"
            )
            return self.tabular(batch[feature_set]).squeeze(-1)  # [batch, members]
        if name == "context_only_mlp":
            # Exact zero at fusion, with no physiology encoder or dependence on
            # current/trajectory tensors. Preserve physiology32,context16 order.
            context_representation = self.context(batch["context"])
            physiology_zero = context_representation.new_zeros(
                (len(context_representation), self.config.hidden)
            )
            representation = torch.cat((physiology_zero, context_representation), dim=1)
        elif name == "full_history_mlp":
            trajectory = batch["trajectory"]
            if tuple(trajectory.shape[1:]) != (
                self.config.history_steps,
                self.config.trajectory_dim,
            ):
                raise ValueError(
                    "Full-history MLP requires the same complete trajectory grid as GRU"
                )
            history = self.tabular(trajectory.flatten(start_dim=1))
            if constructed is not None:
                history = history * constructed
            representation = torch.cat((history, self.context(batch["context"])), dim=1)
        elif name in ("current_mlp", "summary_mlp", "current_plus_history_summary_mlp"):
            descriptor = batch["summary" if name == "summary_mlp" else "current"]
            if name == "current_plus_history_summary_mlp":
                from op35_course.daily_history_summary import daily_history_summary

                descriptor = torch.cat(
                    (descriptor, daily_history_summary(batch["trajectory"])), dim=1
                )
            if self.config.mlp_fusion == "matched_context":
                # Existing tensors carry context first. Feed only physiology
                # descriptors to this branch, matching recurrent context fusion.
                physiology = self.tabular(descriptor[:, self.config.context_dim :])
                if constructed is not None:
                    physiology = physiology * constructed
                representation = torch.cat(
                    (physiology, self.context(batch["context"])), dim=1
                )
            else:
                representation = self.tabular(descriptor)
        else:
            if name == "grud":
                values, mask, delta, aux = (
                    batch[key] for key in ("observed", "mask", "delta", "auxiliary")
                )
                hidden = values.new_zeros((len(values), self.config.hidden))
                last = self.feature_mean.unsqueeze(0).expand(len(values), -1)
                time_scale = values.shape[1] + 1
                hidden_delta = None
                if self.config.physiology_encoding == DAILY:
                    # Daily input gaps already use the 60-day scale. Hidden
                    # decay follows the fixed interval between daily bins.
                    time_scale = 1
                    hidden_delta = torch.full_like(
                        delta[:, 0], 1 / self.config.history_steps
                    )
                for day in range(values.shape[1]):
                    hidden, _, _, _ = self.recurrent(
                        values[:, day],
                        mask[:, day],
                        delta[:, day],
                        aux[:, day],
                        last,
                        self.feature_mean,
                        hidden,
                        time_scale,
                        hidden_delta=hidden_delta,
                    )
                    # An informative cell may be a bound. Its source status
                    # accompanies it in aux, and its scaled bound is carried.
                    last = mask[:, day] * values[:, day] + (1 - mask[:, day]) * last
            elif name == "transformer":
                hidden = self.recurrent(batch["trajectory"])
            else:
                _, hidden = self.recurrent(batch["trajectory"])
                if isinstance(hidden, tuple):
                    hidden = hidden[0]
                hidden = hidden[-1]
            if self.config.dropout_placement == "matched_branch_outputs":
                hidden = self.physiology_output_dropout(hidden)
            if constructed is not None:
                hidden = hidden * constructed
            representation = torch.cat((hidden, self.context(batch["context"])), dim=1)
        if self.config.notes_dim:
            # Presence is the final preprocessing channel. Mask after projection
            # so learned biases cannot create an effective text vector for absent notes.
            projected_notes = self.note(batch["notes"]) * batch["notes"][:, -1:]
            representation = torch.cat((representation, projected_notes), dim=1)
        return self.head(representation).squeeze(-1)

    def loss(self, logits, labels):
        if self.config.architecture == "tabm":
            labels = labels[:, None].expand_as(logits)
        return nn.functional.binary_cross_entropy_with_logits(logits, labels)

    def probabilities(self, logits):
        result = torch.sigmoid(logits)
        return result.mean(dim=1) if self.config.architecture == "tabm" else result


def checkpoint_bytes(model, preprocessor, metadata):
    buffer = io.BytesIO()
    torch.save(
        {
            "config": asdict(model.config),
            "state_dict": model.state_dict(),
            "preprocessor": preprocessor.state(),
            "metadata": metadata,
        },
        buffer,
    )
    return buffer.getvalue()


def daily_grud_train_mean(preprocessor):
    """Express the frozen TRAIN exact-cell mean in the daily predictor coordinates."""
    if encoding_for_manifest(preprocessor.manifest) != DAILY:
        raise ValueError("Daily preprocessing is required for the GRU-D TRAIN mean")
    return (preprocessor.lab_mean - preprocessor.lab_median) / preprocessor.lab_scale


def load_checkpoint_v2(payload):
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    config = ModelConfigV2(**saved["config"])
    daily_grud = config.architecture == "grud" and config.physiology_encoding == DAILY
    preprocessor = (
        PreprocessorV2.from_state(saved["preprocessor"]) if daily_grud else None
    )
    feature_mean = daily_grud_train_mean(preprocessor) if daily_grud else None
    model = RiskModelV2(config, feature_mean=feature_mean)
    model.load_state_dict(saved["state_dict"])
    if daily_grud and not torch.equal(
        model.feature_mean, torch.tensor(feature_mean, dtype=torch.float32)
    ):
        raise ValueError(
            "Saved GRU-D decay mean differs from the frozen TRAIN preprocessing"
        )
    model.eval()
    if preprocessor is None:
        preprocessor = PreprocessorV2.from_state(saved["preprocessor"])
    return model, preprocessor, saved
