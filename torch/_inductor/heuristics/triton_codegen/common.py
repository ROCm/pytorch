"""Helpers shared by the Triton codegen heuristics."""

from __future__ import annotations

import math
from typing import Any, TYPE_CHECKING

from torch._inductor.utils import is_gfx1250_arch


if TYPE_CHECKING:
    from torch._inductor.runtime.hints import DeviceProperties
    from torch._inductor.runtime.triton_compat import Config


def _gfx1250_max_autotune_device(
    inductor_meta: dict[str, Any], triton_meta: dict[str, Any] | None
) -> DeviceProperties | None:
    """The kernel's device if the measured gfx1250 configs apply to it, else None.

    They apply under max-autotune to kernels for gfx1250 or gfx1250-strict, which
    are treated alike, whether or not TDM codegen is on.
    """
    if not (
        inductor_meta.get("max_autotune") or inductor_meta.get("max_autotune_pointwise")
    ):
        return None
    device = (triton_meta or {}).get("device")
    if device is None or device.type != "hip" or not is_gfx1250_arch(str(device.cc)):
        return None
    return device


def _filter_measured_configs(
    configs: list[Config], inductor_meta: dict[str, Any], warp_size: int
) -> list[Config]:
    """The configs that meet the kernel's TMA minimum block sizes, hold at most 256
    elements per thread, and, if the kernel mutates an argument and the config has
    more than one warp, hold at least one element per thread.

    Dropping the others here keeps Inductor from adding a copy of the first config
    with its blocks raised to the TMA minimum, and more than 256 elements per thread
    can take minutes to compile in the AMD LLVM register allocator. With fewer
    elements than threads, warps hold copies of the same elements, and in a kernel
    that loads a buffer it stores to, one warp can load an element another has
    already stored (https://github.com/triton-lang/triton/issues/1615); Inductor's
    barrier for that bug covers only broadcast stores. Any mutated argument counts,
    because inductor_meta does not record which of them the kernel also loads. Only
    the configs given to the autotuner are checked, not the ones it derives from them
    at run time by halving R0_BLOCK or by coordinate descent.
    """
    from torch._inductor.runtime.triton_heuristics import _meets_tma_min_block_sizes

    tma_min_block_sizes = inductor_meta.get("tma_min_block_sizes") or {}
    mutates = bool(inductor_meta.get("mutated_arg_names"))
    kept = []
    for config in configs:
        elements = math.prod(
            value
            for name, value in config.kwargs.items()  # type: ignore[union-attr]
            if name.endswith("BLOCK")
        )
        num_warps = config.num_warps  # type: ignore[union-attr]
        threads = num_warps * warp_size
        if (
            _meets_tma_min_block_sizes(config, tma_min_block_sizes)
            and elements <= 256 * threads
            and not (mutates and num_warps > 1 and elements < threads)
        ):
            kept.append(config)
    return kept
