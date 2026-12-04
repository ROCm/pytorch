"""The FlyDSL FlexAttention kernels and launch planning, from flykernels.

Submodules of ``flykernels.flex_attention`` are imported on first attribute
access, so the lowering imports without flykernels or FlyDSL;
``unavailable_reason`` says whether they can be used.
"""

import functools

from torch._inductor.kernel import flykernels_utils


PACKAGE = "flykernels.flex_attention"
# The kernel package interface this lowering is written against.
API_VERSION = 2


@functools.cache
def unavailable_reason() -> str | None:
    """Why the FlyDSL flex kernels cannot be used, or None."""
    return flykernels_utils.unavailable_reason(PACKAGE, API_VERSION)


def unavailable_error(reason: str) -> str:
    """The error for an explicit ``BACKEND="FLYDSL"`` that cannot be used."""
    return (
        f"BACKEND='FLYDSL' but the FlyDSL flex kernels are unavailable: {reason}. "
        "Install the missing packages, or use BACKEND='TRITON' or "
        "BACKEND=('FLYDSL', 'TRITON') for this flex_attention call."
    )


__getattr__ = flykernels_utils.lazy_submodules(__name__, PACKAGE)
