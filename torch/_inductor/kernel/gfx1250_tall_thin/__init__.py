# mypy: allow-untyped-defs
"""Tall thin bf16 GEMMs on gfx1250 as an extra mm / addmm choice.

Y[M, N] = X[M, K] @ W (+ bias, or + C) with M in the hundred thousands and small N, K is bound by streaming X and
Y through HBM, and the stock templates and hipBLASLt stay well below that on gfx1250. The Gluon kernels in
kernels.py enter tuned_mm / tuned_addmm as an extern choice next to aten and the Triton templates. Off by default:
with config.rocm.gfx1250_tall_thin = "1" (TORCHINDUCTOR_GFX1250_TALL_THIN=1) they are autotuned with the others
under max-autotune and run only where they benchmark faster, with "force" they replace the other choices wherever
a config exists. kernels.py needs Triton with Gluon and is only imported when a kernel is built, this module
imports nothing but torch.

W arrives as W[K, N] (NN) or as a transposed view of W[N, K] (TN), and the layout at run time isn't always the one
seen at lowering, so the launcher reads it per call. A call whose layout has no config runs aten instead.
"""

import logging

import torch

from ... import config as inductor_config


log = logging.getLogger(__name__)


# Configs tuned on bf16 GEMMs with M around 1e6: (weight layout, N, K tuned on) -> (kernel, tile config). P is the
# persistent grid size in multiples of the WGP count. pick_config uses a config for N and K within SPREAD of the size
# it was tuned on, so the entries cover size ranges and never overlap.
TUNED: dict[tuple[str, int, int], tuple[str, dict[str, int]]] = {
    ("TN", 384, 96): ("wres", dict(BM=64, BN=64, BK=32, NSUB=6, NW=4, P=2)),
    ("TN", 576, 256): ("ring", dict(BM=128, BN=128, BK=64, NB=2, NW=4, P=4)),
    ("NN", 576, 256): ("ring", dict(BM=128, BN=128, BK=128, NB=2, NW=8, P=2)),
    ("TN", 256, 576): ("ring", dict(BM=256, BN=128, BK=64, NB=2, NW=8, P=2)),
    ("NN", 256, 576): ("ring", dict(BM=128, BN=256, BK=64, NB=2, NW=8, P=2)),
    ("NN", 96, 384): ("ring", dict(BM=128, BN=128, BK=128, NB=2, NW=4, P=2)),
    ("NN", 96, 96): ("ring", dict(BM=256, BN=128, BK=32, NB=3, NW=8, P=2, SLOT=1)),
    ("TN", 96, 96): ("ring", dict(BM=256, BN=128, BK=32, NB=3, NW=8, P=2, SLOT=1)),
    ("NN", 256, 96): ("ring", dict(BM=128, BN=256, BK=32, NB=3, NW=8, P=2, SLOT=1)),
}
SPREAD = 0.2
MIN_ROWS = 65536
# TDM ops a wave may have in flight on gfx1250
TDM_CAP = 10

_built: dict[tuple, tuple] = {}
_arch: dict[int, str] = {}


def mode() -> str:
    return str(inductor_config.rocm.gfx1250_tall_thin)


def forced() -> bool:
    return mode() == "force"


def _is_gfx1250(index: int) -> bool:
    if index not in _arch:
        try:
            _arch[index] = torch.cuda.get_device_properties(index).gcnArchName.split(
                ":"
            )[0]
        except Exception:
            _arch[index] = ""
    return _arch[index] == "gfx1250"


def _gluon_ok() -> bool:
    try:
        from triton.experimental.gluon import language as ttgl

        return hasattr(ttgl, "amd") and hasattr(ttgl.amd, "gfx1250")
    except Exception:
        return False


def _int(v):
    try:
        return int(v)
    except Exception:
        return None


def _near(x: int, tuned: int) -> bool:
    return abs(x - tuned) <= SPREAD * tuned


def pick_config(lay: str, n: int, k: int):
    """(kernel, tile config) for this weight layout and size, or None."""
    for (t_lay, t_n, t_k), (kern, cfg) in TUNED.items():
        if t_lay != lay or not _near(n, t_n) or not _near(k, t_k):
            continue
        # whole K steps only, a partial last K step never ran on hardware
        if k % cfg["BK"]:
            return None
        k_steps = k // cfg["BK"]
        # one LDS buffer per ring slot needs the slot of every K step known at compile time
        if cfg.get("SLOT") and k_steps % cfg["NB"]:
            return None
        # W resident: this tile's X loads and the next tile's have to fit in the TDM queue, and it never ran with a
        # partial column tile
        if kern == "wres" and (2 * k_steps > TDM_CAP or n % cfg["BN"]):
            return None
        return kern, cfg
    return None


def has_config(n: int, k: int) -> bool:
    return any(pick_config(lay, n, k) is not None for lay in ("NN", "TN"))


def use_gfx1250_tall_thin(mat1, mat2, layout, inp=None) -> bool:
    """Lowering time gate. The weight layout isn't checked here, the launcher picks it per call."""
    md = mode()
    if md == "0" or torch.version.hip is None:
        return False
    if md != "force" and not (
        inductor_config.max_autotune or inductor_config.max_autotune_gemm
    ):
        return False
    dev = layout.device
    if dev.type != "cuda" or not _is_gfx1250(dev.index or 0) or not _gluon_ok():
        return False
    if not _expert_scheduling_off():
        return False
    nodes = [mat1, mat2] + ([inp] if inp is not None else [])
    if (
        any(t.get_dtype() != torch.bfloat16 for t in nodes)
        or layout.dtype != torch.bfloat16
    ):
        return False
    s1, s2 = [_int(s) for s in mat1.get_size()], [_int(s) for s in mat2.get_size()]
    if None in s1 or None in s2 or len(s1) != 2 or len(s2) != 2:
        return False
    m, k, n = s1[0], s1[1], s2[1]
    if m < MIN_ROWS or not has_config(n, k):
        return False
    if _int(mat1.get_stride()[1]) != 1:
        return False
    if inp is not None:
        si = [_int(s) for s in inp.get_size()]
        if si not in ([n], [1, n], [m, n]):
            return False
    return True


def resolve(x, w, inp, y):
    """Per call decision: (config key, kernel, config, W as the kernel reads it, bias, C), or None for aten."""
    if x.dim() != 2 or w.dim() != 2 or y.dim() != 2:
        return None
    if (
        any(t.dtype != torch.bfloat16 for t in (x, w, y))
        or x.stride(1) != 1
        or y.stride(1) != 1
    ):
        return None
    k, n = w.shape
    if x.shape[1] != k or tuple(y.shape) != (x.shape[0], n) or x.shape[0] < MIN_ROWS:
        return None
    if w.stride(1) == 1:
        lay, wt = "NN", w
    elif w.stride(0) == 1:
        lay, wt = "TN", w.t()
    else:
        return None
    key = (lay, n, k)
    picked = pick_config(lay, n, k)
    if picked is None:
        return None
    bias = c = None
    if inp is not None:
        if inp.dtype != torch.bfloat16:
            return None
        if inp.dim() == 1 and inp.shape[0] == n and inp.stride(0) == 1:
            bias = inp
        elif (
            inp.dim() == 2
            and inp.shape[1] == n
            and (inp.shape[0] == 1 or inp.stride(0) == 0)
            and inp.stride(1) == 1
        ):
            bias = inp[0]
        elif (
            inp.dim() == 2 and tuple(inp.shape) == tuple(y.shape) and inp.stride(1) == 1
        ):
            c = inp
        else:
            return None
    # TDM descriptors and the 16 byte stores need 16 byte aligned bases and row pitches
    for t in (x, wt, y, bias, c):
        if t is not None and t.data_ptr() % 16:
            return None
    for s in (x.stride(0), wt.stride(0), y.stride(0)) + (
        (c.stride(0),) if c is not None else ()
    ):
        if (2 * s) % 16:
            return None
    kern, cfg = picked
    return key, kern, cfg, wt, bias, c


def build(kern, cfg, n, k, trans_w, has_bias, has_c, rows, n_wgp):
    """(kernel, constexprs, num_warps, grid size)"""
    from triton import cdiv

    from . import kernels as kk

    bm, bn, bk, nw = cfg["BM"], cfg["BN"], cfg["BK"], cfg["NW"]
    acc, sl_x, sl_w, st = kk.layouts(bm, bn, bk, nw, trans_w)
    meta = dict(
        N=n,
        K=k,
        BM=bm,
        BN=bn,
        BK=bk,
        TRANS_W=trans_w,
        HAS_BIAS=has_bias,
        HAS_C=has_c,
        SL_X=sl_x,
        SL_W=sl_w,
        ACC=acc,
        ST_L=st,
    )
    if kern == "wres":
        nsub = cfg["NSUB"]
        ng = cdiv(n, nsub * bn)
        meta.update(NSUB=nsub, NG=ng, TDM_CAP=TDM_CAP)
        grid = max(ng, cfg["P"] * n_wgp // ng * ng)
        return kk.wres_kernel, meta, nw, grid
    meta.update(NB=cfg["NB"], SLOT=cfg.get("SLOT", 0))
    grid = min(cfg["P"] * n_wgp, cdiv(rows, bm))
    return kk.ring_kernel, meta, nw, grid


def _expert_scheduling_off() -> bool:
    # In gfx1250 expert scheduling mode the compiler has to place the VGPR hazard waits itself, and the LLVM in
    # Triton 3.8 misses the ones between a WMMA reading a register and a later load writing it, which these kernels
    # have (fixed in llvm-project 12c4c0bf0269).
    # The kernels are only used with it off (TRITON_HIP_USE_EXPERT_SCHEDULING=0), a per kernel switch doesn't exist.
    try:
        from triton.backends.amd.compiler import is_expert_scheduling_enabled

        return not is_expert_scheduling_enabled("gfx1250")
    except Exception:
        return False


def launch(x, w, inp, y) -> bool:
    """True if the gfx1250 kernel wrote y, False if the caller has to run aten."""
    if not _expert_scheduling_off():
        return False
    r = resolve(x, w, inp, y)
    if r is None:
        return False
    key, kern, cfg, wt, bias, c = r
    rows = x.shape[0]
    bkey = (key, rows, bias is not None, c is not None, x.device.index)
    b = _built.get(bkey)
    if b is None:
        n_wgp = torch.cuda.get_device_properties(x.device).multi_processor_count
        b = build(
            kern,
            cfg,
            key[1],
            key[2],
            key[0] == "TN",
            bias is not None,
            c is not None,
            rows,
            n_wgp,
        )
        _built[bkey] = b
    fn, meta, nw, grid = b
    args = (
        x,
        wt,
        y,
        bias if bias is not None else y,
        c if c is not None else y,
        rows,
        x.stride(0),
        wt.stride(0),
        y.stride(0),
        c.stride(0) if c is not None else y.stride(0),
    )
    fn[(grid,)](*args, **meta, num_warps=nw)
    return True


def gfx1250_tall_thin_mm(mat1, mat2, *, out):
    if not launch(mat1, mat2, None, out):
        torch.mm(mat1, mat2, out=out)
    return out


def gfx1250_tall_thin_addmm(inp, mat1, mat2, *, out, alpha=1, beta=1):
    if alpha != 1 or beta != 1 or not launch(mat1, mat2, inp, out):
        torch.addmm(inp, mat1, mat2, out=out, alpha=alpha, beta=beta)
    return out
