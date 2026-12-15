"""The FlyDSL FlexGEMM kernel, its planning and epilogue runtime, from roc-dsl-kernels.

The lowering uses ``interface``, the family's public API, and the generated code
the epilogue runtime; submodules are imported on first attribute access, so the
lowering imports without roc-dsl-kernels or FlyDSL; ``unavailable_reason`` says
whether they can be used.
"""

import functools

from torch._inductor.kernel import roc_dsl_kernels_utils


PACKAGE = "roc_dsl_kernels.flex_gemm"
# The kernel package interface this lowering is written against.
API_VERSION = 5


@functools.cache
def unavailable_reason() -> str | None:
    """Why the FlyDSL FlexGEMM kernel cannot be used, or None."""
    return roc_dsl_kernels_utils.unavailable_reason(
        PACKAGE, API_VERSION, "`roc-dsl-kernels` with flex_gemm"
    )


__getattr__ = roc_dsl_kernels_utils.lazy_submodules(__name__, PACKAGE)
