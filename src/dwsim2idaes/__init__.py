"""Convert DWSIM flowsheets into equation-oriented IDAES/Pyomo models."""
__version__ = "0.4.0"

from .reader import DwsimReadError, read_flowsheet  # noqa: E402
from .thermo import SUPPORTED_PACKAGES  # noqa: E402
from .codegen import Conversion, ConversionError, convert, SUPPORTED_UNITS  # noqa: E402
from .api import convert_file, load_module, validate, Validation  # noqa: E402
from .analysis import (  # noqa: E402
    GridResult,
    grid_sweep,
    OptimizationResult,
    SensitivityResult,
    SweepResult,
    optimize_flowsheet,
    parametric_sweep,
    sensitivity_analysis,
)
from .audit import Audit, audit_file, audit_flowsheet  # noqa: E402
from .graph import to_dot, to_html_report, to_mermaid  # noqa: E402

__all__ = [
    "__version__",
    "read_flowsheet",
    "DwsimReadError",
    "SUPPORTED_PACKAGES",
    "SUPPORTED_UNITS",
    "convert",
    "convert_file",
    "Conversion",
    "ConversionError",
    "load_module",
    "validate",
    "Validation",
    "Audit",
    "audit_file",
    "audit_flowsheet",
    "grid_sweep",
    "GridResult",
    "parametric_sweep",
    "SweepResult",
    "sensitivity_analysis",
    "SensitivityResult",
    "optimize_flowsheet",
    "OptimizationResult",
    "to_mermaid",
    "to_dot",
    "to_html_report",
]
