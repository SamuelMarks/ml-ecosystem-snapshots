"""Immutable Pydantic report schemas for compliance scoring and snippet verification.

Re-exports canonical Tier-0 compliance report models and pure AST scorers from
`ml_switcheroo_types.diagnostics`.
"""

from __future__ import annotations

import typing_extensions
from ml_switcheroo_types.diagnostics import (
    FILE_COMPLIANCE_MONOID as FILE_COMPLIANCE_MONOID,
)
from ml_switcheroo_types.diagnostics import (
    ComplianceMismatchEntry as ComplianceMismatchEntry,
)
from ml_switcheroo_types.diagnostics import (
    ComplianceReport as ComplianceReport,
)
from ml_switcheroo_types.diagnostics import (
    ComplianceScoreReport as ComplianceScoreReport,
)
from ml_switcheroo_types.diagnostics import (
    FileComplianceResult as FileComplianceResult,
)
from ml_switcheroo_types.diagnostics import (
    NamespaceAlignmentRule as NamespaceAlignmentRule,
)
from ml_switcheroo_types.diagnostics import (
    ParamSignatureTuple as ParamSignatureTuple,
)
from ml_switcheroo_types.diagnostics import (
    SnippetComplianceReport as SnippetComplianceReport,
)
from ml_switcheroo_types.diagnostics import (
    score_fw_adapters as score_fw_adapters,
)
from ml_switcheroo_types.diagnostics import (
    score_ir_classes as score_ir_classes,
)

FileComplianceStats: typing_extensions.TypeAlias = FileComplianceResult

__all__ = [
    "ComplianceMismatchEntry",
    "ComplianceReport",
    "ComplianceScoreReport",
    "FILE_COMPLIANCE_MONOID",
    "FileComplianceResult",
    "FileComplianceStats",
    "NamespaceAlignmentRule",
    "ParamSignatureTuple",
    "SnippetComplianceReport",
    "score_fw_adapters",
    "score_ir_classes",
]
