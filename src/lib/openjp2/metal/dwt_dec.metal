/*
 * The copyright in this software is being made available under the 2-clauses
 * BSD License, included below. This software may be subject to other third
 * party and contributor rights, including patent rights, and no such rights
 * are granted under this license.
 *
 * Copyright (c) 2026, Mart Jansink
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS `AS IS'
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

/*
 * Inverse 9/7 DWT, one 1-D pass (horizontal or vertical) of one resolution
 * level per dispatch, bit-identical to opj_dwt_decode_tile_97().
 *
 * A line (a row for the horizontal pass, a column for the vertical one) of
 * n samples holds the low band in [0, sn) and the high band in [sn, n). In
 * output positions p, low sample i goes to p = a + 2i and high sample j to
 * p = b + 2j (a = cas, b = 1 - cas). The CPU then runs, per sample,
 *   1. low *= K, high *= two_invK
 *   2. low  p = fma(x[p - 1] + x[p + 1], -delta, low  p)
 *   3. high p = fma(x[p - 1] + x[p + 1], -gamma, high p)
 *   4. low  p = fma(x[p - 1] + x[p + 1], -beta,  low  p)
 *   5. high p = fma(x[p - 1] + x[p + 1], -alpha, high p)
 * where x[-1] is x[1], and a sample at p = n - 1 uses fma(x[p - 1],
 * c + c, x[p]) instead. The NEON code uses fused multiply-adds
 * (vfmaq_f32); the kernel uses fma() with the same operands, and fp
 * contraction is off so that nothing else gets fused. Lines of n <= 1 are
 * copied unchanged, as on the CPU.
 *
 * A threadgroup takes TL lines and TP output positions. It loads the
 * positions [P0 - 4, P1 + 4) (clipped to the line) into threadgroup memory,
 * runs the steps there and writes back [P0, P1): each step reads the
 * neighbours at p - 1 and p + 1, so a halo of 4 covers the four lifting
 * steps. Halo samples whose neighbours were not loaded are left as they
 * are; no output depends on them. The pass is out of place (src and dst
 * differ), as threadgroups read samples that others write.
 */

#include <metal_stdlib>
using namespace metal;

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

/* Layout shared with opj_metal_dwt_dec.m */
struct dwt_params {
    uint n;       /* samples per line */
    uint sn;      /* low band samples */
    uint cas;     /* parity of the first sample */
    uint nlines;
    uint stride;  /* samples per row of src and dst */
    uint pad0;
    uint pad1;
    uint pad2;
    float c[6];   /* K, two_invK, -delta, -gamma, -beta, -alpha */
    float pad3;
    float pad4;
};

#define DWT_HALO 4u

/* The lifting of one tile. tl and tp: this thread's line and position lane;
 * loc(q, l) is the threadgroup memory index of loaded position q of line l */
template <bool VERT, uint TL, uint TP, uint NTP>
static inline void dwt97_tile(device const float* src, device float* dst,
                              constant dwt_params& P, threadgroup float* loc,
                              uint line_tile, uint pos_tile, uint tl, uint tp)
{
    const uint LOADW = TP + 2u * DWT_HALO;
    const uint n = P.n;
    const uint a = P.cas;
    const uint sn = P.sn;
    const uint line = line_tile * TL + tl;
    const bool line_ok = line < P.nlines;
    const uint P0 = pos_tile * TP;
    const uint P1 = min(P0 + TP, n);
    const uint Q0 = P0 >= DWT_HALO ? P0 - DWT_HALO : 0u;
    const uint Q1 = min(P1 + DWT_HALO, n);
    const uint nq = Q1 - Q0;

#define LOC(q) loc[VERT ? (q) * TL + tl : tl * LOADW + (q)]
#define ADDR(idx) (VERT ? (ulong)(idx) * P.stride + line : \
                          (ulong)line * P.stride + (idx))

    /* Gather in output order */
    for (uint q = tp; q < nq; q += NTP) {
        const uint p = Q0 + q;
        const uint idx = ((p & 1u) == a) ? (p - a) >> 1 : sn + ((p - (1u - a)) >> 1);
        LOC(q) = line_ok ? src[ADDR(idx)] : 0.0f;
    }

    if (n > 1u) {
        /* each thread scales the samples it gathered */
        for (uint q = tp; q < nq; q += NTP) {
            const uint p = Q0 + q;
            LOC(q) = LOC(q) * (((p & 1u) == a) ? P.c[0] : P.c[1]);
        }
        for (uint s = 0; s < 4u; ++s) {
            const uint par = (s & 1u) ? 1u - a : a;
            const float c = P.c[2 + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = tp; q < nq; q += NTP) {
                const uint p = Q0 + q;
                uint pl;
                if ((p & 1u) != par) {
                    continue;
                }
                pl = p == 0u ? 1u : p - 1u;
                if (pl < Q0) {
                    continue;
                }
                if (p + 1u < n) {
                    if (p + 1u >= Q1) {
                        continue;
                    }
                    LOC(q) = fma(LOC(pl - Q0) + LOC(q + 1u), c, LOC(q));
                } else {
                    LOC(q) = fma(LOC(pl - Q0), c + c, LOC(q));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (line_ok) {
        for (uint q = (P0 - Q0) + tp; q < (P1 - Q0); q += NTP) {
            dst[ADDR(Q0 + q)] = LOC(q);
        }
    }
#undef LOC
#undef ADDR
}

/* The tile geometry (H_TL, H_TP, H_NTP, V_TL, V_TP, V_NTP) is defined by
 * opj_metal_dwt_dec.m in front of this source. */

/* Horizontal pass: threads (NTP positions, TL rows) per threadgroup, grid
 * (position tiles, row tiles) */
kernel void dwt97_dec_h(device const float* src [[buffer(0)]],
                        device float* dst [[buffer(1)]],
                        constant dwt_params& P [[buffer(2)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float loc[H_TL * (H_TP + 2u * DWT_HALO)];
    dwt97_tile<false, H_TL, H_TP, H_NTP>(src, dst, P, loc, tg.y, tg.x, tid.y,
                                         tid.x);
}

/* Vertical pass: threads (TL columns, NTP positions) per threadgroup, grid
 * (column tiles, position tiles) */
kernel void dwt97_dec_v(device const float* src [[buffer(0)]],
                        device float* dst [[buffer(1)]],
                        constant dwt_params& P [[buffer(2)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float loc[(V_TP + 2u * DWT_HALO) * V_TL];
    dwt97_tile<true, V_TL, V_TP, V_NTP>(src, dst, P, loc, tg.x, tg.y, tid.x,
                                        tid.y);
}
