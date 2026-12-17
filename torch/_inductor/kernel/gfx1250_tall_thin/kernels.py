# mypy: allow-untyped-defs
"""Gluon kernels for tall thin bf16 GEMMs on gfx1250: Y[R, N] = X[R, K] @ W (+ bias) (+ C), R large, N and K small.

X is [R, K] row major, Y and C [R, N] row major, bias [N]. W is [K, N] row major, or [N, K] row major with
TRANS_W. Both kernels run a persistent grid where a program owns row tiles, load with TDM into LDS, multiply
with WMMA 16x16x32 and store the result as whole 128 byte lines with the streaming (.cs) hint.

ring_kernel: X and W tiles go through an NB deep LDS ring, the loads run NB - 1 K steps ahead, also across tile
boundaries, so the next tile's loads are in flight during the current epilogue. SLOT=1 gives every ring slot its
own allocation, with the slot known at compile time, so the barrier pass can see that the next load and this
step's reads touch different buffers (needs K steps per tile % NB == 0).

wres_kernel: a program owns NSUB * BN output columns, its part of W stays in LDS for the whole run and X goes
through a two tile ring. Used where K is small and W reuse matters more than the ring depth.
"""

import math

from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl


G = ttgl.amd.gfx1250


@gluon.jit
def _tile_of(s, pid, P, NPN: ttgl.constexpr):
    g = (pid + (s // NPN) * P) * NPN + s % NPN
    return g // NPN, g % NPN


@gluon.jit
def _produce(
    p,
    total,
    pid,
    P,
    x_desc,
    w_desc,
    xb,
    wb,
    KI: ttgl.constexpr,
    NPN: ttgl.constexpr,
    BM: ttgl.constexpr,
    BN: ttgl.constexpr,
    BK: ttgl.constexpr,
    NB: ttgl.constexpr,
    TRANS_W: ttgl.constexpr,
):
    # predicated off TDM loads don't count on tensorcnt, so a fixed wait count goes wrong past the end. Past the
    # end the last real step is loaded again into the free slot instead, so every load is real and counted.
    pe = ttgl.minimum(p, total - 1)
    pred = (total > 0).to(ttgl.int32)
    s = pe // KI
    k = pe % KI
    pm, pn = _tile_of(s, pid, P, NPN)
    G.tdm.async_load(x_desc, [pm * BM, k * BK], xb.index(p % NB), pred=pred)
    if TRANS_W:
        G.tdm.async_load(w_desc, [pn * BN, k * BK], wb.index(p % NB), pred=pred)
    else:
        G.tdm.async_load(w_desc, [k * BK, pn * BN], wb.index(p % NB), pred=pred)


@gluon.jit
def _pick(i: ttgl.constexpr, b0, b1, b2, b3):
    if i == 0:
        r = b0
    elif i == 1:
        r = b1
    elif i == 2:
        r = b2
    else:
        r = b3
    return r


@gluon.jit
def _produce_s(
    p,
    total,
    pid,
    P,
    x_desc,
    w_desc,
    xs,
    ws,
    KI: ttgl.constexpr,
    NPN: ttgl.constexpr,
    BM: ttgl.constexpr,
    BN: ttgl.constexpr,
    BK: ttgl.constexpr,
    TRANS_W: ttgl.constexpr,
):
    pe = ttgl.minimum(p, total - 1)
    pred = (total > 0).to(ttgl.int32)
    s = pe // KI
    k = pe % KI
    pm, pn = _tile_of(s, pid, P, NPN)
    G.tdm.async_load(x_desc, [pm * BM, k * BK], xs, pred=pred)
    if TRANS_W:
        G.tdm.async_load(w_desc, [pn * BN, k * BK], ws, pred=pred)
    else:
        G.tdm.async_load(w_desc, [k * BK, pn * BN], ws, pred=pred)


@gluon.jit
def ring_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    bias_ptr,
    c_ptr,
    R,
    stride_xr,
    stride_wa,
    stride_yr,
    stride_cr,
    N: ttgl.constexpr,
    K: ttgl.constexpr,
    BM: ttgl.constexpr,
    BN: ttgl.constexpr,
    BK: ttgl.constexpr,
    NB: ttgl.constexpr,
    TRANS_W: ttgl.constexpr,
    HAS_BIAS: ttgl.constexpr,
    HAS_C: ttgl.constexpr,
    SLOT: ttgl.constexpr,
    SL_X: ttgl.constexpr,
    SL_W: ttgl.constexpr,
    ACC: ttgl.constexpr,
    ST_L: ttgl.constexpr,
):
    """X and W through an NB deep LDS ring, a program walks all N tiles of each row tile it owns."""
    OPA: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC, 8)
    OPB: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC, 8)
    KI: ttgl.constexpr = (K + BK - 1) // BK
    NPN: ttgl.constexpr = (N + BN - 1) // BN
    pid = ttgl.program_id(0)
    P = ttgl.num_programs(0)
    npm = ttgl.cdiv(R, BM)
    my_tiles = ttgl.cdiv(npm - pid, P) * NPN
    total = my_tiles * KI

    x_desc = G.tdm.make_tensor_descriptor(
        base=x_ptr,
        shape=(R, K),
        strides=(stride_xr, 1),
        block_shape=(BM, BK),
        layout=SL_X,
    )
    if TRANS_W:
        w_desc = G.tdm.make_tensor_descriptor(
            base=w_ptr,
            shape=(N, K),
            strides=(stride_wa, 1),
            block_shape=(BN, BK),
            layout=SL_W,
        )
    else:
        w_desc = G.tdm.make_tensor_descriptor(
            base=w_ptr,
            shape=(K, N),
            strides=(stride_wa, 1),
            block_shape=(BK, BN),
            layout=SL_W,
        )
    if SLOT:
        ttgl.static_assert(KI % NB == 0)
        ttgl.static_assert(NB <= 4)
        x0 = ttgl.allocate_shared_memory(
            x_desc.dtype, x_desc.block_shape, x_desc.layout
        )
        w0 = ttgl.allocate_shared_memory(
            w_desc.dtype, w_desc.block_shape, w_desc.layout
        )
        x1 = ttgl.allocate_shared_memory(
            x_desc.dtype, x_desc.block_shape, x_desc.layout
        )
        w1 = ttgl.allocate_shared_memory(
            w_desc.dtype, w_desc.block_shape, w_desc.layout
        )
        x2 = x1
        w2 = w1
        x3 = x1
        w3 = w1
        if NB > 2:
            x2 = ttgl.allocate_shared_memory(
                x_desc.dtype, x_desc.block_shape, x_desc.layout
            )
            w2 = ttgl.allocate_shared_memory(
                w_desc.dtype, w_desc.block_shape, w_desc.layout
            )
        if NB > 3:
            x3 = ttgl.allocate_shared_memory(
                x_desc.dtype, x_desc.block_shape, x_desc.layout
            )
            w3 = ttgl.allocate_shared_memory(
                w_desc.dtype, w_desc.block_shape, w_desc.layout
            )
    else:
        xb = ttgl.allocate_shared_memory(
            x_desc.dtype, [NB] + x_desc.block_shape, x_desc.layout
        )
        wb = ttgl.allocate_shared_memory(
            w_desc.dtype, [NB] + w_desc.block_shape, w_desc.layout
        )

    for i in ttgl.static_range(NB - 1):
        if SLOT:
            _produce_s(
                i,
                total,
                pid,
                P,
                x_desc,
                w_desc,
                _pick(i, x0, x1, x2, x3),
                _pick(i, w0, w1, w2, w3),
                KI,
                NPN,
                BM,
                BN,
                BK,
                TRANS_W,
            )
        else:
            _produce(
                i,
                total,
                pid,
                P,
                x_desc,
                w_desc,
                xb,
                wb,
                KI,
                NPN,
                BM,
                BN,
                BK,
                NB,
                TRANS_W,
            )

    for s in range(my_tiles):
        pm, pn = _tile_of(s, pid, P, NPN)
        acc = ttgl.zeros((BM, BN), ttgl.float32, ACC)
        for kk in ttgl.static_range(KI):
            it = s * KI + kk
            if SLOT:
                # step it reads slot kk % NB, the next load goes into (kk + NB - 1) % NB, the slot of step it - 1
                G.tdm.async_wait((NB - 2) * 2)
                ttgl.barrier()
                _produce_s(
                    it + NB - 1,
                    total,
                    pid,
                    P,
                    x_desc,
                    w_desc,
                    _pick((kk + NB - 1) % NB, x0, x1, x2, x3),
                    _pick((kk + NB - 1) % NB, w0, w1, w2, w3),
                    KI,
                    NPN,
                    BM,
                    BN,
                    BK,
                    TRANS_W,
                )
                a = _pick(kk % NB, x0, x1, x2, x3).load(layout=OPA)
                if TRANS_W:
                    b = _pick(kk % NB, w0, w1, w2, w3).permute([1, 0]).load(layout=OPB)
                else:
                    b = _pick(kk % NB, w0, w1, w2, w3).load(layout=OPB)
                acc = G.wmma(a, b, acc)
            else:
                _produce(
                    it + NB - 1,
                    total,
                    pid,
                    P,
                    x_desc,
                    w_desc,
                    xb,
                    wb,
                    KI,
                    NPN,
                    BM,
                    BN,
                    BK,
                    NB,
                    TRANS_W,
                )
                G.tdm.async_wait((NB - 1) * 2)
                a = xb.index(it % NB).load(layout=OPA)
                if TRANS_W:
                    b = wb.index(it % NB).permute([1, 0]).load(layout=OPB)
                else:
                    b = wb.index(it % NB).load(layout=OPB)
                acc = G.wmma(a, b, acc)

        om = pm * BM + ttgl.arange(0, BM, layout=ttgl.SliceLayout(1, ACC))
        on = pn * BN + ttgl.arange(0, BN, layout=ttgl.SliceLayout(0, ACC))
        if HAS_BIAS:
            bv = ttgl.load(bias_ptr + on, mask=on < N, other=0.0)
            acc = acc + bv.to(ttgl.float32)[None, :]
        if HAS_C:
            cmask = (om[:, None] < R) & (on[None, :] < N)
            cv = ttgl.load(
                c_ptr + om[:, None] * stride_cr + on[None, :], mask=cmask, other=0.0
            )
            acc = acc + cv.to(ttgl.float32)
        out = ttgl.convert_layout(acc.to(ttgl.bfloat16), ST_L)
        sm = pm * BM + ttgl.arange(0, BM, layout=ttgl.SliceLayout(1, ST_L))
        sn = pn * BN + ttgl.arange(0, BN, layout=ttgl.SliceLayout(0, ST_L))
        offs = sm[:, None] * stride_yr + sn[None, :]
        msk = (sm[:, None] < R) & (sn[None, :] < N)
        G.buffer_store(out, y_ptr, offs, mask=msk, cache=".cs")


@gluon.jit
def _wres_tile(
    s,
    my_tiles,
    m0,
    MP,
    n0,
    R,
    xb,
    wb,
    x_desc,
    y_ptr,
    bias_ptr,
    c_ptr,
    stride_yr,
    stride_cr,
    N: ttgl.constexpr,
    K: ttgl.constexpr,
    BM: ttgl.constexpr,
    BN: ttgl.constexpr,
    BK: ttgl.constexpr,
    NSUB: ttgl.constexpr,
    TRANS_W: ttgl.constexpr,
    HAS_BIAS: ttgl.constexpr,
    HAS_C: ttgl.constexpr,
    ACC: ttgl.constexpr,
    ST_L: ttgl.constexpr,
    TDM_CAP: ttgl.constexpr,
):
    OPA: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC, 8)
    OPB: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC, 8)
    KI: ttgl.constexpr = (K + BK - 1) // BK
    cur = s % 2
    nxt = 1 - cur
    pm = m0 + s * MP
    # tensorcnt retires loads in order: with tile s + 1 in flight, KI outstanding loads means tile s is in LDS.
    # The next tile's loads are predicated rather than branched around so every path has the same wait; past
    # the last tile a predicated off load doesn't count, so that tile waits for everything.
    more = s + 1 < my_tiles
    for k in ttgl.static_range(KI):
        if KI + k + 1 > TDM_CAP:
            G.tdm.async_wait(TDM_CAP - 1)
        G.tdm.async_load(
            x_desc,
            [(pm + MP) * BM, k * BK],
            xb.index(nxt * KI + k),
            pred=more.to(ttgl.int32),
        )
    G.tdm.async_wait(KI)
    if s + 1 >= my_tiles:
        G.tdm.async_wait(0)
    for j in ttgl.static_range(NSUB):
        acc = ttgl.zeros((BM, BN), ttgl.float32, ACC)
        for k in ttgl.static_range(KI):
            a = xb.index(cur * KI + k).load(layout=OPA)
            if TRANS_W:
                b = wb.index(j * KI + k).permute([1, 0]).load(layout=OPB)
            else:
                b = wb.index(j * KI + k).load(layout=OPB)
            acc = G.wmma(a, b, acc)
        cn = n0 + j * BN
        if HAS_BIAS:
            on = cn + ttgl.arange(0, BN, layout=ttgl.SliceLayout(0, ACC))
            bv = ttgl.load(bias_ptr + on, mask=on < N, other=0.0)
            acc = acc + bv.to(ttgl.float32)[None, :]
        sm = pm * BM + ttgl.arange(0, BM, layout=ttgl.SliceLayout(1, ST_L))
        sn = cn + ttgl.arange(0, BN, layout=ttgl.SliceLayout(0, ST_L))
        msk = (sm[:, None] < R) & (sn[None, :] < N)
        if HAS_C:
            cv = G.buffer_load(
                c_ptr, sm[:, None] * stride_cr + sn[None, :], mask=msk, other=0.0
            )
            acc = acc + ttgl.convert_layout(cv, ACC).to(ttgl.float32)
        out = acc.to(ttgl.bfloat16)
        G.buffer_store(
            ttgl.convert_layout(out, ST_L),
            y_ptr,
            sm[:, None] * stride_yr + sn[None, :],
            mask=msk,
            cache=".cs",
        )


@gluon.jit
def wres_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    bias_ptr,
    c_ptr,
    R,
    stride_xr,
    stride_wa,
    stride_yr,
    stride_cr,
    N: ttgl.constexpr,
    K: ttgl.constexpr,
    BM: ttgl.constexpr,
    BN: ttgl.constexpr,
    BK: ttgl.constexpr,
    NSUB: ttgl.constexpr,
    NG: ttgl.constexpr,
    TRANS_W: ttgl.constexpr,
    HAS_BIAS: ttgl.constexpr,
    HAS_C: ttgl.constexpr,
    SL_X: ttgl.constexpr,
    SL_W: ttgl.constexpr,
    ACC: ttgl.constexpr,
    ST_L: ttgl.constexpr,
    TDM_CAP: ttgl.constexpr,
):
    """W for NSUB * BN output columns stays in LDS, X row tiles go through a two tile ring."""
    KI: ttgl.constexpr = (K + BK - 1) // BK
    NW: ttgl.constexpr = NSUB * BN
    PRO: ttgl.constexpr = NSUB * KI + KI
    # gfx1250 takes at most TDM_CAP TDM ops in flight per wave: this tile's loads plus the next tile's must fit
    ttgl.static_assert(2 * KI <= TDM_CAP, "KI too large for TDM_CAP, raise BK")
    pid = ttgl.program_id(0)
    P = ttgl.num_programs(0)
    g = pid % NG
    m0 = pid // NG
    MP = P // NG
    npm = ttgl.cdiv(R, BM)
    my_tiles = ttgl.cdiv(npm - m0, MP)
    n0 = g * NW

    xb = ttgl.allocate_shared_memory(ttgl.bfloat16, [2 * KI, BM, BK], SL_X)
    if TRANS_W:
        wb = ttgl.allocate_shared_memory(ttgl.bfloat16, [NSUB * KI, BN, BK], SL_W)
    else:
        wb = ttgl.allocate_shared_memory(ttgl.bfloat16, [NSUB * KI, BK, BN], SL_W)

    x_desc = G.tdm.make_tensor_descriptor(
        base=x_ptr,
        shape=(R, K),
        strides=(stride_xr, 1),
        block_shape=(BM, BK),
        layout=SL_X,
    )
    if TRANS_W:
        w_desc = G.tdm.make_tensor_descriptor(
            base=w_ptr,
            shape=(N, K),
            strides=(stride_wa, 1),
            block_shape=(BN, BK),
            layout=SL_W,
        )
    else:
        w_desc = G.tdm.make_tensor_descriptor(
            base=w_ptr,
            shape=(K, N),
            strides=(stride_wa, 1),
            block_shape=(BK, BN),
            layout=SL_W,
        )
    for j in ttgl.static_range(NSUB):
        for k in ttgl.static_range(KI):
            if j * KI + k >= TDM_CAP:
                G.tdm.async_wait(TDM_CAP - 1)
            if TRANS_W:
                G.tdm.async_load(w_desc, [n0 + j * BN, k * BK], wb.index(j * KI + k))
            else:
                G.tdm.async_load(w_desc, [k * BK, n0 + j * BN], wb.index(j * KI + k))
    for k in ttgl.static_range(KI):
        if NSUB * KI + k >= TDM_CAP:
            G.tdm.async_wait(TDM_CAP - 1)
        G.tdm.async_load(
            x_desc, [m0 * BM, k * BK], xb.index(k), pred=(my_tiles > 0).to(ttgl.int32)
        )
    if PRO > TDM_CAP - KI:
        G.tdm.async_wait(TDM_CAP - KI)

    for s in range(my_tiles):
        _wres_tile(
            s,
            my_tiles,
            m0,
            MP,
            n0,
            R,
            xb,
            wb,
            x_desc,
            y_ptr,
            bias_ptr,
            c_ptr,
            stride_yr,
            stride_cr,
            N,
            K,
            BM,
            BN,
            BK,
            NSUB,
            TRANS_W,
            HAS_BIAS,
            HAS_C,
            ACC,
            ST_L,
            TDM_CAP,
        )


def layouts(BM, BN, BK, num_warps, trans_w):
    """WMMA accumulator, padded LDS layouts for X and W, and the whole line store layout (8 bf16 per lane)."""
    wb = [(0, 1)] + [(1 << i, 0) for i in range(int(math.log2(num_warps // 2)))]
    acc = ttgl.amd.AMDWMMALayout(3, True, wb, [], [16, 16, 32])
    sl_x = ttgl.PaddedSharedLayout.with_identity_for([[BK, 8]], [BM, BK], [1, 0])
    if trans_w:
        sl_w = ttgl.PaddedSharedLayout.with_identity_for([[BK, 8]], [BN, BK], [1, 0])
    else:
        sl_w = ttgl.PaddedSharedLayout.with_identity_for([[BN, 16]], [BK, BN], [1, 0])
    tpr = min(32, BN // 8)
    st = ttgl.BlockedLayout([1, 8], [32 // tpr, tpr], [num_warps, 1], [1, 0])
    return acc, sl_x, sl_w, st
