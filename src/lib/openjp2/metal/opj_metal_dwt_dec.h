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
 * Inverse 9/7 DWT of whole tile-components on Apple GPUs through Metal.
 * The samples are bit-identical to those of opj_dwt_decode_tile_97() on
 * arm64 (see dwt_dec.metal).
 *
 * Plain C API; the implementation is Objective-C (opj_metal_dwt_dec.m).
 */

#ifndef OPJ_METAL_DWT_DEC_H
#define OPJ_METAL_DWT_DEC_H

#include "openjpeg.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Most resolutions of a tile-component (OPJ_J2K_MAXRLVLS) */
#define OPJ_METAL_DWT_DEC_MAX_RES 33

typedef struct opj_metal_dwt_dec_comp {
    /* The tile-component samples (floats): page-aligned, bytes a multiple */
    /* of the page size, as for opj_metal_t1_dec_set_planes()               */
    OPJ_INT32* plane;
    OPJ_SIZE_T bytes;
    OPJ_UINT32 stride;  /* samples per row */
    OPJ_UINT32 numres;  /* resolutions to reconstruct, 1 to MAX_RES */
    /* x0, y0, x1, y1 of resolutions 0 to numres - 1 (tilec->resolutions) */
    OPJ_INT32 res[OPJ_METAL_DWT_DEC_MAX_RES][4];
} opj_metal_dwt_dec_comp;

/*
 * Threading: any number of callers at a time. The device, library and
 * pipelines are process-wide, created lazily and thread-safely on first
 * use. Each call takes a context (a command queue and a scratch buffer of
 * the size of the largest plane, kept for later calls) from a pool, so
 * concurrent calls each hold one.
 *
 * OPJ_METAL_DWT_DEC_DEBUG_FAIL in the environment (tests) makes every run
 * return -1 after the GPU has reconstructed the planes.
 */

/* Reconstructs the n tile-components in place, in one command buffer, and */
/* waits for it. Returns 1 when done, 0 when nothing was changed (no Metal, */
/* an unsupported layout or out of memory: run the CPU DWT), -1            */
/* when the GPU run failed after it may have changed the planes. gpu_s, if */
/* not NULL, gets the GPU execution time in seconds.                        */
int opj_metal_dwt_dec_97(const opj_metal_dwt_dec_comp* comps, OPJ_UINT32 n,
                         double* gpu_s);

/* Process-wide number of tile-components reconstructed on the GPU so far */
OPJ_UINT64 opj_metal_dwt_dec_comp_count(void);

#ifdef __cplusplus
}
#endif

#endif /* OPJ_METAL_DWT_DEC_H */
