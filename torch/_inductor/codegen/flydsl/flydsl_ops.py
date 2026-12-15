"""Inductor's pointwise ops as FlyDSL code, for the FlyDSL templates.

The printer is roc-dsl-kernels' ``device.pointwise_printer``, kept beside
``device.pointwise``, the runtime its code calls (imported as
``RUNTIME_ALIAS``); ``flex_attention.mod_ops`` is the flex mods' policy on it.
Both are plain Python. Lowerings import this module without roc-dsl-kernels:
the FLYDSL backends refuse to lower without it, so the stand-ins below are
never printed with.
"""

from __future__ import annotations

import dataclasses
from typing import Any, TYPE_CHECKING

from ...ops_handler import DefaultHandler


if TYPE_CHECKING:
    import torch


try:
    from roc_dsl_kernels.device.pointwise_printer import (
        BYTE_FLOATS,
        compute_dtype,
        fly_type,
        FLY_TYPES,
        FlyDSLOps,
        FlyDSLValue,
        OCML_MATH,
        RUNTIME_ALIAS,
        RUNTIME_MODULE,
        UNARY_MATH,
    )
    from roc_dsl_kernels.flex_attention.interface import ModOps
except ImportError:
    RUNTIME_MODULE = "roc_dsl_kernels.device.pointwise"
    RUNTIME_ALIAS = "fpw"
    FLY_TYPES: dict[torch.dtype, str] = {}
    BYTE_FLOATS: dict[torch.dtype, str | None] = {}
    UNARY_MATH: dict[str, str] = {}
    OCML_MATH: tuple[str, ...] = ()

    def fly_type(dtype: torch.dtype) -> str | None:
        return None

    def compute_dtype(dtype: torch.dtype) -> torch.dtype:
        return dtype

    @dataclasses.dataclass(frozen=True)
    class FlyDSLValue:  # type: ignore[no-redef]
        name: str
        dtype: torch.dtype

        def __str__(self) -> str:
            return self.name

    class FlyDSLOps(DefaultHandler):  # type: ignore[no-redef]
        def _default(
            self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> Any:
            raise NotImplementedError("FlyDSL code requires roc-dsl-kernels")

    class ModOps(FlyDSLOps):  # type: ignore[no-redef]
        pass


__all__ = [
    "BYTE_FLOATS",
    "compute_dtype",
    "fly_type",
    "FLY_TYPES",
    "FlyDSLOps",
    "FlyDSLValue",
    "ModOps",
    "OCML_MATH",
    "RUNTIME_ALIAS",
    "RUNTIME_MODULE",
    "UNARY_MATH",
]
