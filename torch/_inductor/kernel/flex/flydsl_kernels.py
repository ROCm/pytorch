"""The FlexAttention kernels and launch planning that FlyDSL ships.

Submodules of ``flydsl.kernels.flex_attention`` are imported on first attribute
access, so the lowering imports without FlyDSL; ``unavailable_reason`` says
whether they can be used.
"""

import functools
import importlib
from types import ModuleType


PACKAGE = "flydsl.kernels.flex_attention"
# The kernel package interface this lowering is written against.
API_VERSION = 1


@functools.cache
def unavailable_reason() -> str | None:
    """Why the FlyDSL flex kernels cannot be used, or None."""
    from torch._inductor.codegen.flydsl import flydsl_utils

    if not flydsl_utils.runtime_available():
        return "requires ROCm and the FlyDSL runtime"
    try:
        package = importlib.import_module(PACKAGE)
    except ImportError:
        return f"requires a FlyDSL release that ships {PACKAGE}"
    version = getattr(package, "API_VERSION", None)
    if version != API_VERSION:
        return f"requires {PACKAGE} API version {API_VERSION}, found {version}"
    return None


def __getattr__(name: str) -> ModuleType:
    if name.startswith("__"):
        raise AttributeError(name)
    try:
        module = importlib.import_module(f"{PACKAGE}.{name}")
    except ModuleNotFoundError as error:
        if error.name != f"{PACKAGE}.{name}":
            raise
        raise AttributeError(f"{__name__!r} has no attribute {name!r}") from error
    globals()[name] = module
    return module
