"""CASTOR model architecture and ranking statistics."""

from castor_gw.models.castor import (
    AttnPool,
    TDEncoder,
    TDSiameseModel,
)
from castor_gw.models.statistics import (
    combined_statistic_numpy,
    combined_statistic_torch,
    frame_coherence_numpy,
    signal_log_odds_from_logits_numpy,
    signal_log_odds_from_logits_torch,
)

__all__ = [
    "AttnPool",
    "TDEncoder",
    "TDSiameseModel",
    "combined_statistic_numpy",
    "combined_statistic_torch",
    "frame_coherence_numpy",
    "signal_log_odds_from_logits_numpy",
    "signal_log_odds_from_logits_torch",
]
