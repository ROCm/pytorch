"""The FlyDSL FlexGEMM kernel, its planning and epilogue runtime, from flykernels.

Submodules of ``flykernels.flex_gemm`` are imported on first attribute access,
so the lowering imports without flykernels or FlyDSL; ``unavailable_reason``
says whether they can be used.
"""

import functools

from torch._inductor.kernel import flykernels_utils


PACKAGE = "flykernels.flex_gemm"
# The kernel package interface this lowering is written against.
API_VERSION = 1


@functools.cache
def unavailable_reason() -> str | None:
    """Why the FlyDSL FlexGEMM kernel cannot be used, or None."""
    return flykernels_utils.unavailable_reason(
        PACKAGE, API_VERSION, "`flykernels` with flex_gemm"
    )


__getattr__ = flykernels_utils.lazy_submodules(__name__, PACKAGE)
