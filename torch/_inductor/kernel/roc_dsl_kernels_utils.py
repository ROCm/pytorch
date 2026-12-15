"""Gates for the roc-dsl-kernels kernel families the FLYDSL backends lower to.

Each family's ``flydsl_kernels`` module checks its package's ``API_VERSION``
and imports the package's submodules on first attribute access, so the
lowerings import without roc-dsl-kernels or FlyDSL.
"""

import importlib
import sys
from collections.abc import Callable
from types import ModuleType


def unavailable_reason(
    package: str, api_version: int, dependency: str = "`roc-dsl-kernels`"
) -> str | None:
    """Why the roc-dsl-kernels family ``package`` cannot be used, or None."""
    from torch._inductor.codegen.flydsl import flydsl_utils

    if not flydsl_utils.runtime_available():
        return "requires ROCm and the FlyDSL runtime"
    try:
        module = importlib.import_module(package)
    except ImportError:
        return f"requires the optional dependency {dependency} (pip install roc-dsl-kernels)"
    version = getattr(module, "API_VERSION", None)
    if version != api_version:
        return f"requires {package} API version {api_version}, found {version}"
    return None


def lazy_submodules(module_name: str, package: str) -> Callable[[str], ModuleType]:
    """The module ``__getattr__`` of ``module_name`` that imports ``package``'s
    submodules on first access and keeps them as its attributes."""

    def __getattr__(name: str) -> ModuleType:
        if name.startswith("__"):
            raise AttributeError(name)
        try:
            submodule = importlib.import_module(f"{package}.{name}")
        except ModuleNotFoundError as error:
            if error.name != f"{package}.{name}":
                raise
            raise AttributeError(
                f"{module_name!r} has no attribute {name!r}"
            ) from error
        setattr(sys.modules[module_name], name, submodule)
        return submodule

    return __getattr__
