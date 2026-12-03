"""Rich CLI summary and single-file offline HTML forensic dashboard."""

from voice_guard.report.html_dashboard import (
    CalibrationBin,
    FlaggedCallSample,
    FlaggedTurnSample,
    ForensicReportData,
    compute_calibration_bins,
    generate_html_dashboard,
)

__all__ = [
    "CalibrationBin",
    "FlaggedCallSample",
    "FlaggedTurnSample",
    "ForensicReportData",
    "compute_calibration_bins",
    "generate_html_dashboard",
]
