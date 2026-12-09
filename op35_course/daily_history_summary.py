"""Fixed exact-cell summaries for the daily physiology grid."""

import torch

from op35_course.daily_encoding_v5 import DAYS, FEATURES, WIDTH

HISTORY_SUMMARY_WIDTH = 6 * FEATURES


def daily_history_summary(trajectory: torch.Tensor) -> torch.Tensor:
    """Produce six 29-field blocks in canonical physiology feature order.

    Blocks are the fraction of days with an exact cell, its mean, minimum
    and maximum scaled value, the latest minus previous exact scaled value,
    and the elapsed time between those readings as a fraction of the window.
    Unavailable summaries are zero. The exact-count block identifies whether
    a feature has enough measurements for each statistic.
    """
    if (
        trajectory.ndim != 3
        or trajectory.shape[1:] != (DAYS, WIDTH)
        or trajectory.dtype != torch.float32
    ):
        raise ValueError(
            "Daily history summaries require a float32 batch of 60-by-261 trajectories"
        )

    values = trajectory[:, :, :FEATURES]
    exact = trajectory[:, :, FEATURES : 2 * FEATURES] == 1
    ages = trajectory[:, :, 7 * FEATURES : 8 * FEATURES]
    counts = exact.sum(dim=1)
    mean = values.masked_fill(~exact, 0).sum(dim=1) / counts.clamp_min(1)
    minimum = values.masked_fill(~exact, torch.inf).amin(dim=1)
    maximum = values.masked_fill(~exact, -torch.inf).amax(dim=1)
    minimum = torch.where(counts > 0, minimum, 0)
    maximum = torch.where(counts > 0, maximum, 0)

    days = torch.arange(DAYS, device=trajectory.device).view(1, DAYS, 1)
    last_two = torch.where(exact, days, -1).topk(2, dim=1)
    newest_value, previous_value = values.gather(1, last_two.indices).unbind(dim=1)
    newest_age, previous_age = ages.gather(1, last_two.indices).unbind(dim=1)
    newest_day, previous_day = last_two.values.unbind(dim=1)
    # The age at its own bin end is available for each retained exact report.
    elapsed = (newest_day - previous_day).to(trajectory.dtype) / DAYS + (
        previous_age - newest_age
    )
    change = torch.where(counts >= 2, newest_value - previous_value, 0)
    elapsed = torch.where(counts >= 2, elapsed, 0)

    return torch.cat(
        (counts.to(trajectory.dtype) / DAYS, mean, minimum, maximum, change, elapsed),
        dim=1,
    )
