"""
NKI kernel: weight gradient of a stride-1 Conv1d.

    gw[k, ci, co] = sum_{n, l} xpad[n, ci, l + k * dilation] * gy[n, co, l]

where xpad is x zero-padded by `padding` on both sides. The contraction runs over
(n, l), so l has to sit on the partition axis of the Tensor Engine. Each
(batch, 128-sample) tile of x and gy is read from HBM once into SBUF, transposed on
the Tensor Engine (one transpose per tap for x, one per 128 output channels for gy)
and multiplied into K PSUM accumulators that stay resident for the whole reduction.

Launched with a grid of the LNC degree; each program reduces its share of the tiles
and writes its partial sum to out[program]. The caller adds the partials.
"""

import nki
import nki.isa as nisa
import nki.language as nl

P = 128          # partitions / Tensor Engine rows
MAX_TAPS = 6     # one PSUM bank per tap accumulator, 2 of the 8 banks left for transposes
CO_CHUNK = 512   # PSUM free size (fp32, one bank)
L_BLOCK = 2048   # samples per HBM load (16 tiles of 128)


@nki.jit
def conv1d_wgrad(x, gy, K, padding, dilation):
    """x [N, Ci, L], gy [N, Co, Lo] (same dtype) -> partial weight gradients
    [n_programs, K, Ci, Co] float32 with Lo = L + 2 * padding - dilation * (K - 1)."""
    N, Ci, L = x.shape
    _, Co, Lo = gy.shape
    halo = dilation * (K - 1)
    assert Lo == L + 2 * padding - halo, "gy length does not match a stride-1 conv of x"
    assert K <= MAX_TAPS, "more taps than PSUM banks for the accumulators"
    dt = x.dtype

    if nl.program_ndim() != 0:
        n_prg = nl.num_programs(0)
        pid = nl.program_id(0)
    else:
        n_prg = 1
        pid = 0
    out = nl.ndarray((n_prg, K, Ci, Co), dtype=nl.float32, buffer=nl.shared_hbm)

    # work items: (batch, block of L_BLOCK output samples), split between programs
    n_blk = (Lo + L_BLOCK - 1) // L_BLOCK
    items = []
    for n in range(N):
        for b in range(n_blk):
            items.append((n, b))
    mine = items[pid::n_prg]

    for ci0 in range(0, Ci, P):
        ci_sz = min(P, Ci - ci0)
        for co0 in range(0, Co, CO_CHUNK):
            co_sz = min(CO_CHUNK, Co - co0)
            acc = []
            for k in range(K):
                # a whole bank per accumulator: no other matmul shares its bank
                acc.append(nl.ndarray((P, CO_CHUNK), dtype=nl.float32, buffer=nl.psum,
                                      name=f"acc_{ci0}_{co0}_{k}"))
            first = True
            for (n, b) in mine:
                l0 = b * L_BLOCK
                lb = min(L_BLOCK, Lo - l0)
                # x window in padded coordinates [l0, l0 + lb + halo) -> x indices minus padding
                w = lb + halo
                xw = nl.ndarray((ci_sz, L_BLOCK + halo), dtype=dt, buffer=nl.sbuf, name=f"xw_{ci0}_{co0}_{n}_{b}")
                lo = l0 - padding
                a = max(lo, 0)
                e = min(lo + w, L)
                if a > lo or e < lo + w:
                    nisa.memset(dst=xw[0:ci_sz, 0:w], value=0.0)
                nisa.dma_copy(dst=xw[0:ci_sz, a - lo:e - lo], src=x[n, ci0:ci0 + ci_sz, a:e])
                # gy block, 128 channels per partition tile
                n_cot = (co_sz + P - 1) // P
                gyw = []
                for c in range(n_cot):
                    c_sz = min(P, co_sz - c * P)
                    g = nl.ndarray((P, L_BLOCK), dtype=dt, buffer=nl.sbuf, name=f"gyw_{ci0}_{co0}_{n}_{b}_{c}")
                    nisa.dma_copy(dst=g[0:c_sz, 0:lb], src=gy[n, co0 + c * P:co0 + c * P + c_sz, l0:l0 + lb])
                    gyw.append(g)
                for t in range(0, lb, P):
                    ts = min(P, lb - t)
                    # gy^T tile [ts, co_sz]
                    gyT = nl.ndarray((P, CO_CHUNK), dtype=dt, buffer=nl.sbuf, name=f"gyT_{ci0}_{co0}_{n}_{b}_{t}")
                    for c in range(n_cot):
                        c_sz = min(P, co_sz - c * P)
                        tp = nl.ndarray((P, P), dtype=dt, buffer=nl.psum, name=f"tpg_{ci0}_{co0}_{n}_{b}_{t}_{c}")
                        nisa.nc_transpose(dst=tp[0:ts, 0:c_sz], data=gyw[c][0:c_sz, t:t + ts])
                        nisa.tensor_copy(dst=gyT[0:ts, c * P:c * P + c_sz], src=tp[0:ts, 0:c_sz])
                    for k in range(K):
                        s = t + k * dilation
                        tpx = nl.ndarray((P, P), dtype=dt, buffer=nl.psum, name=f"tpx_{ci0}_{co0}_{n}_{b}_{t}_{k}")
                        nisa.nc_transpose(dst=tpx[0:ts, 0:ci_sz], data=xw[0:ci_sz, s:s + ts])
                        xT = nl.ndarray((P, P), dtype=dt, buffer=nl.sbuf, name=f"xT_{ci0}_{co0}_{n}_{b}_{t}_{k}")
                        nisa.tensor_copy(dst=xT[0:ts, 0:ci_sz], src=tpx[0:ts, 0:ci_sz])
                        nisa.nc_matmul(dst=acc[k][0:ci_sz, 0:co_sz], stationary=xT[0:ts, 0:ci_sz],
                                       moving=gyT[0:ts, 0:co_sz], accumulate=not first)
                    first = False
            for k in range(K):
                r = nl.ndarray((ci_sz, co_sz), dtype=nl.float32, buffer=nl.sbuf, name=f"res_{ci0}_{co0}_{k}")
                if first:   # this program had no work: write zeros
                    nisa.memset(dst=r, value=0.0)
                else:
                    nisa.tensor_copy(dst=r, src=acc[k][0:ci_sz, 0:co_sz])
                nisa.dma_copy(dst=out[pid, k, ci0:ci0 + ci_sz, co0:co0 + co_sz], src=r)
    return out
