import unittest

import numpy as np
import pandas as pd
import torch
from op35_course.daily_encoding_v5 import ENCODING, FEATURES, WIDTH
from op35_course.daily_history_summary import HISTORY_SUMMARY_WIDTH
from op35_course.demo import FitSettings, run
from op35_course.evaluation_v2 import DEFAULT_SEEDS, aggregate_seed_probabilities
from op35_course.neural_models_v2 import ModelConfigV2, RiskModelV2
from op35_course.operating_point import confusion_counts, select_validation_threshold


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cutoff_includes_tied_scores(self):
        y = [0, 1, 1, 0, 1]
        scores = [0.9, 0.8, 0.4, 0.4, 0.4]
        threshold = select_validation_threshold(y, scores)
        self.assertEqual(threshold, 0.4)
        self.assertEqual(
            confusion_counts(y, scores, threshold),
            {
                "true_positive": 3,
                "false_positive": 2,
                "true_negative": 0,
                "false_negative": 0,
            },
        )

    def test_ensemble_requires_all_seed_votes(self):
        predictions = pd.DataFrame(
            {
                "visit_id": ["synthetic-visit"] * 3,
                "mrn_key": ["synthetic-patient"] * 3,
                "split_set": ["validation"] * 3,
                "model": ["gru"] * 3,
                "observed_dashboard_event": [1] * 3,
                "probability": [0.10, 0.20, 0.60],
                "seed": DEFAULT_SEEDS,
            }
        )
        result = aggregate_seed_probabilities(predictions, ["gru"], "validation")
        self.assertAlmostEqual(result["probability"].iat[0], 0.30)
        with self.assertRaises(ValueError):
            aggregate_seed_probabilities(predictions.iloc[:2], ["gru"], "validation")

    def test_daily_neural_roster_forward_pass(self):
        batch = {
            "context": torch.ones(3, 2),
            "trajectory": torch.zeros(3, 60, WIDTH),
            "current": torch.zeros(3, 2 + WIDTH),
            "observed": torch.zeros(3, 60, FEATURES),
            "mask": torch.zeros(3, 60, FEATURES),
            "delta": torch.zeros(3, 60, FEATURES),
            "auxiliary": torch.zeros(3, 60, 8 * FEATURES),
        }
        architectures = (
            "current_mlp",
            "full_history_mlp",
            "gru",
            "context_only_mlp",
            "current_plus_history_summary_mlp",
            "rnn",
            "lstm",
            "grud",
            "transformer",
            "tabm",
        )
        for name in architectures:
            with self.subTest(model=name):
                width = 2 + WIDTH
                if name == "current_plus_history_summary_mlp":
                    width += HISTORY_SUMMARY_WIDTH
                config = ModelConfigV2(
                    architecture=name,
                    features=FEATURES,
                    auxiliary_dim=8 * FEATURES,
                    context_dim=2,
                    tabular_dim=width,
                    trajectory_dim=WIDTH,
                    physiology_encoding=ENCODING,
                    mlp_fusion="matched_context",
                    dropout_placement="legacy"
                    if name == "tabm"
                    else "matched_branch_outputs",
                )
                mean = np.zeros(FEATURES) if name == "grud" else None
                model = RiskModelV2(config, feature_mean=mean).eval()
                with torch.no_grad():
                    raw = model(batch)
                    self.assertEqual(raw.shape, (3, 8) if name == "tabm" else (3,))
                    self.assertEqual(model.probabilities(raw).shape, (3,))
                    self.assertTrue(torch.isfinite(raw).all())

    def test_synthetic_pipeline(self):
        report = run(FitSettings(max_epochs=2), bootstrap_replicates=20)
        self.assertEqual(report["data"], "synthetic")
        self.assertEqual(len(report["test"]), 3)
        for result in report["test"].values():
            self.assertTrue(0.0 <= result["average_precision"] <= 1.0)
            self.assertEqual(
                sum(
                    value
                    for key, value in result.items()
                    if key.startswith(("true_", "false_"))
                ),
                72,
            )
        self.assertEqual(len(report["paired_contrasts"]), 2)
