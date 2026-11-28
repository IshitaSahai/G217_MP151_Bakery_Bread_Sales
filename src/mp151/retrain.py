"""Retrain the champion on newer data and decide whether to promote it."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from mp151.monitoring import positive_predictions


def chronological_split(frame, fraction, date_column):
    """Split by date without shuffling; the first ``fraction`` of rows comes first."""
    ordered = frame.sort_values(date_column, kind="stable")
    split = int(len(ordered) * fraction)
    if not 0 < split < len(ordered):
        raise ValueError("A chronological split requires rows on both sides.")
    return ordered.iloc[:split], ordered.iloc[split:]


def should_promote(baseline_mae, retrained_mae, ratio):
    """Promote only when the retrained model beats the baseline by the configured margin."""
    return retrained_mae <= ratio * baseline_mae


@dataclass
class RetrainResult:
    retrained: object
    expanded: pd.DataFrame
    baseline_mae: float
    retrained_mae: float
    promote: bool

    @property
    def decision(self):
        return "promote" if self.promote else "keep"


def retrain_and_compare(baseline, train, later, columns, target, date_column, later_fraction, ratio):
    """Refit ``baseline`` on train plus the earlier part of ``later`` and compare both on the rest."""
    later_fit, check = chronological_split(later, later_fraction, date_column)
    expanded = pd.concat([train, later_fit], ignore_index=True)
    retrained = clone(baseline).fit(expanded[columns], expanded[target])
    baseline_mae = float(mean_absolute_error(check[target], positive_predictions(baseline, check[columns])))
    retrained_mae = float(mean_absolute_error(check[target], positive_predictions(retrained, check[columns])))
    return RetrainResult(
        retrained, expanded, baseline_mae, retrained_mae, should_promote(baseline_mae, retrained_mae, ratio),
    )
