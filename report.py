"""Top-level alias for CML race report utilities."""

from cml.report import (
    CarRoundMetrics,
    analyze_race_logs,
    build_plain_summary,
    compute_efficiency,
    generate_race_report,
    rank_car_metrics,
)

__all__ = [
    "CarRoundMetrics",
    "analyze_race_logs",
    "build_plain_summary",
    "compute_efficiency",
    "generate_race_report",
    "rank_car_metrics",
]

