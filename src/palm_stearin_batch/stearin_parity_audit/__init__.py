"""Six-mode execution parity auditing, fault-replay verification, and memory benchmarking."""

from palm_stearin_batch.stearin_parity_audit.contracts import (
    BenchmarkReport,
    FaultReplayReport,
    ModeAuditEntry,
    ParityAuditReport,
    ResumeParityReport,
)
from palm_stearin_batch.resume_batch_session import ResumeBenchmarkReport
from palm_stearin_batch.stearin_parity_audit.service import (
    StearinParityAuditor,
    build_synthetic_slurry_lot,
)

__all__ = [
    "BenchmarkReport",
    "FaultReplayReport",
    "ModeAuditEntry",
    "ParityAuditReport",
    "ResumeBenchmarkReport",
    "ResumeParityReport",
    "StearinParityAuditor",
    "build_synthetic_slurry_lot",
]
