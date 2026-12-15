"""The FlyDSL FlexAttention kernels and launch planning, from roc-dsl-kernels.

The lowering uses only ``interface``, the family's public API, imported on first
attribute access so the lowering imports without roc-dsl-kernels or FlyDSL;
``unavailable_reason`` says whether it can be used.
"""

import functools

from torch._inductor.kernel import roc_dsl_kernels_utils


PACKAGE = "roc_dsl_kernels.flex_attention"
# The kernel package interface this lowering is written against.
API_VERSION = 4


@functools.cache
def unavailable_reason() -> str | None:
    """Why the FlyDSL flex kernels cannot be used, or None."""
    return roc_dsl_kernels_utils.unavailable_reason(PACKAGE, API_VERSION)


def unavailable_error(reason: str) -> str:
    """The error for an explicit ``BACKEND="FLYDSL"`` that cannot be used."""
    return (
        f"BACKEND='FLYDSL' but the FlyDSL flex kernels are unavailable: {reason}. "
        "Install the missing packages, or use BACKEND='TRITON' or "
        "BACKEND=('FLYDSL', 'TRITON') for this flex_attention call."
    )


__getattr__ = roc_dsl_kernels_utils.lazy_submodules(__name__, PACKAGE)
