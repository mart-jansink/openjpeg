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


/* Metal inverse 9/7 DWT, host side. Compiled with -fobjc-arc. See
 * opj_metal_dwt_dec.h and dwt_dec.metal. */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

#include "opj_metal_dwt_dec.h"
#include "opj_metal_common.h"
#include "opj_metal_dwt_dec_src.h" /* generated: opj_metal_dwt_dec_src[], _len */

/* Layout shared with dwt_dec.metal */
typedef struct {
    uint32_t n;
    uint32_t sn;
    uint32_t cas;
    uint32_t nlines;
    uint32_t stride;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    float c[6];
    float pad3;
    float pad4;
} opj_mtl_dwt_params;

_Static_assert(sizeof(opj_mtl_dwt_params) == 64, "params layout");

/* Tile geometry, defined in front of dwt_dec.metal: lines (TL) and output */
/* positions (TP) per threadgroup, threads along the positions (NTP). The  */
/* GPU time hardly depends on it (within 10% over 2 to 8 rows, 128 to 512  */
/* positions, 16 to 64 columns and 32 to 128 positions).                  */
static const unsigned OPJ_MTL_DWT_H_TL = 4;
static const unsigned OPJ_MTL_DWT_H_TP = 256;
static const unsigned OPJ_MTL_DWT_H_NTP = 64;
static const unsigned OPJ_MTL_DWT_V_TL = 32;
static const unsigned OPJ_MTL_DWT_V_TP = 64;
static const unsigned OPJ_MTL_DWT_V_NTP = 8;

/* The lifting coefficients of dwt.c, and its two_invK (opj_v8dwt_decode()) */
static const float opj_mtl_dwt_alpha = -1.586134342f;
static const float opj_mtl_dwt_beta  = -0.052980118f;
static const float opj_mtl_dwt_gamma = 0.882911075f;
static const float opj_mtl_dwt_delta = 0.443506852f;
static const float opj_mtl_dwt_K     = 1.230174105f;
static const float opj_mtl_dwt_two_invK = 1.625732422f;

@interface OPJMetalDwtShared : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLComputePipelineState> psoH;
@property(nonatomic, strong) id<MTLComputePipelineState> psoV;
@property(nonatomic, strong) NSMutableArray* freeCtxs; /* OPJMetalDwtCtx */
@end

@implementation OPJMetalDwtShared
@end

/* What a call holds: its own queue, so that the calls of parallel decoders */
/* overlap on the GPU, and the scratch plane of the horizontal passes      */
@interface OPJMetalDwtCtx : NSObject
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLBuffer> scratch; /* private storage */
@end

@implementation OPJMetalDwtCtx
@end

static OPJMetalDwtShared* g_dwt_shared = nil;
static int g_dwt_debug_fail = 0;
static _Atomic uint64_t g_dwt_comps = 0;

OPJ_UINT64 opj_metal_dwt_dec_comp_count(void)
{
    return atomic_load(&g_dwt_comps);
}

static void opj_mtl_dwt_init_shared(void* unused)
{
    (void)unused;
    @autoreleasepool {
        OPJMetalDwtShared* s = [OPJMetalDwtShared new];
        g_dwt_debug_fail = getenv("OPJ_METAL_DWT_DEC_DEBUG_FAIL") != NULL;
        s.device = MTLCreateSystemDefaultDevice();
        if (!s.device) {
            fprintf(stderr, "opj_metal_dwt_dec: no Metal device\n");
            return;
        }
        NSString* body = [[NSString alloc] initWithBytes:opj_metal_dwt_dec_src
                                                  length:opj_metal_dwt_dec_src_len
                                                encoding:NSUTF8StringEncoding];
        NSString* src = [NSString stringWithFormat:
                         @"#define H_TL %uu\n#define H_TP %uu\n#define H_NTP %uu\n"
                         "#define V_TL %uu\n#define V_TP %uu\n#define V_NTP %uu\n%@",
                         OPJ_MTL_DWT_H_TL, OPJ_MTL_DWT_H_TP, OPJ_MTL_DWT_H_NTP,
                         OPJ_MTL_DWT_V_TL, OPJ_MTL_DWT_V_TP, OPJ_MTL_DWT_V_NTP,
                         body];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        /* no reassociation or fusing beyond the fma() of the kernel */
        opts.mathMode = MTLMathModeSafe;
        NSError* err = nil;
        id<MTLLibrary> lib = [s.device newLibraryWithSource:src options:opts
                                                      error:&err];
        if (!lib) {
            fprintf(stderr, "opj_metal_dwt_dec: shader compilation failed: %s\n",
                    err.localizedDescription.UTF8String);
            return;
        }
        s.psoH = opj_mtl_pso(s.device, lib, @"dwt97_dec_h");
        s.psoV = opj_mtl_pso(s.device, lib, @"dwt97_dec_v");
        if (!s.psoH || !s.psoV) {
            return;
        }
        if (s.psoH.maxTotalThreadsPerThreadgroup <
                OPJ_MTL_DWT_H_TL * OPJ_MTL_DWT_H_NTP ||
                s.psoV.maxTotalThreadsPerThreadgroup <
                OPJ_MTL_DWT_V_TL * OPJ_MTL_DWT_V_NTP) {
            fprintf(stderr, "opj_metal_dwt_dec: unsupported GPU (threadgroup "
                    "%lu)\n",
                    (unsigned long)s.psoV.maxTotalThreadsPerThreadgroup);
            return;
        }
        s.freeCtxs = [NSMutableArray new];
        g_dwt_shared = s;
    }
}

static OPJMetalDwtShared* opj_mtl_dwt_shared(void)
{
    static dispatch_once_t once;
    dispatch_once_f(&once, NULL, opj_mtl_dwt_init_shared);
    return g_dwt_shared;
}

/* Width and height of resolution r of c */
static uint32_t opj_mtl_dwt_rw(const opj_metal_dwt_dec_comp* c, OPJ_UINT32 r)
{
    return (uint32_t)(c->res[r][2] - c->res[r][0]);
}

static uint32_t opj_mtl_dwt_rh(const opj_metal_dwt_dec_comp* c, OPJ_UINT32 r)
{
    return (uint32_t)(c->res[r][3] - c->res[r][1]);
}

/* OPJ_TRUE if the GPU can take c: resolutions that grow, fit the plane and */
/* fit the 32-bit indices of the kernels                                    */
static OPJ_BOOL opj_mtl_dwt_check(const opj_metal_dwt_dec_comp* c)
{
    OPJ_UINT32 r;
    uint64_t rw, rh;
    if (c->numres < 1 || c->numres > OPJ_METAL_DWT_DEC_MAX_RES ||
            c->plane == NULL || c->stride == 0) {
        return OPJ_FALSE;
    }
    for (r = 0; r < c->numres; ++r) {
        if (c->res[r][0] < 0 || c->res[r][1] < 0 ||
                c->res[r][2] < c->res[r][0] || c->res[r][3] < c->res[r][1]) {
            return OPJ_FALSE;
        }
        if (r > 0 && (opj_mtl_dwt_rw(c, r) < opj_mtl_dwt_rw(c, r - 1) ||
                      opj_mtl_dwt_rh(c, r) < opj_mtl_dwt_rh(c, r - 1))) {
            return OPJ_FALSE;
        }
    }
    rw = opj_mtl_dwt_rw(c, c->numres - 1);
    rh = opj_mtl_dwt_rh(c, c->numres - 1);
    return rw <= c->stride && rh * c->stride * sizeof(float) <= c->bytes &&
           rh * c->stride <= 0xffffffffu;
}

int opj_metal_dwt_dec_97(const opj_metal_dwt_dec_comp* comps, OPJ_UINT32 n,
                         double* gpu_s)
{
    OPJMetalDwtShared* s = opj_mtl_dwt_shared();
    OPJMetalDwtCtx* ctx = nil;
    size_t scratch_bytes = 0;
    OPJ_UINT32 i;
    int ret = 0;

    if (gpu_s) {
        *gpu_s = 0;
    }
    if (!s) {
        return 0;
    }
    for (i = 0; i < n; ++i) {
        const opj_metal_dwt_dec_comp* c = &comps[i];
        size_t need;
        if (!opj_mtl_dwt_check(c)) {
            return 0;
        }
        need = (size_t)opj_mtl_dwt_rh(c, c->numres - 1) * c->stride *
               sizeof(float);
        if (c->numres > 1 && need > scratch_bytes) {
            scratch_bytes = need;
        }
    }
    if (scratch_bytes == 0) {
        return 1; /* nothing to reconstruct */
    }

    @autoreleasepool {
        @synchronized(s) {
            if (s.freeCtxs.count) {
                ctx = s.freeCtxs.lastObject;
                [s.freeCtxs removeLastObject];
            }
        }
        if (!ctx) {
            ctx = [OPJMetalDwtCtx new];
            ctx.queue = [s.device newCommandQueue];
            if (!ctx.queue) {
                return 0;
            }
        }
        if (!ctx.scratch || ctx.scratch.length < scratch_bytes) {
            ctx.scratch = nil;
            ctx.scratch = [s.device newBufferWithLength:scratch_bytes
                                               options:MTLResourceStorageModePrivate];
        }
        if (ctx.scratch) {
            opj_mtl_dwt_params p;
            NSMutableArray* planes = [NSMutableArray arrayWithCapacity:n];
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            BOOL ok = cb != nil && enc != nil;

            memset(&p, 0, sizeof(p));
            p.c[0] = opj_mtl_dwt_K;
            p.c[1] = opj_mtl_dwt_two_invK;
            p.c[2] = -opj_mtl_dwt_delta;
            p.c[3] = -opj_mtl_dwt_gamma;
            p.c[4] = -opj_mtl_dwt_beta;
            p.c[5] = -opj_mtl_dwt_alpha;

            for (i = 0; ok && i < n; ++i) {
                const opj_metal_dwt_dec_comp* c = &comps[i];
                id<MTLBuffer> plane;
                OPJ_UINT32 r;
                if (c->numres <= 1) {
                    continue;
                }
                plane = [s.device newBufferWithBytesNoCopy:c->plane
                                                    length:c->bytes
                                                   options:MTLResourceStorageModeShared
                                               deallocator:nil];
                if (!plane) {
                    ok = NO;
                    break;
                }
                [planes addObject:plane];
                p.stride = c->stride;
                for (r = 1; r < c->numres; ++r) {
                    const uint32_t rw = opj_mtl_dwt_rw(c, r);
                    const uint32_t rh = opj_mtl_dwt_rh(c, r);
                    if (rw == 0 || rh == 0) {
                        continue;
                    }

                    /* Rows: plane -> scratch */
                    p.n = rw;
                    p.sn = opj_mtl_dwt_rw(c, r - 1);
                    p.cas = (uint32_t)(c->res[r][0] % 2);
                    p.nlines = rh;
                    [enc setComputePipelineState:s.psoH];
                    [enc setBuffer:plane offset:0 atIndex:0];
                    [enc setBuffer:ctx.scratch offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc dispatchThreadgroups:
                     MTLSizeMake((rw + OPJ_MTL_DWT_H_TP - 1) / OPJ_MTL_DWT_H_TP,
                                 (rh + OPJ_MTL_DWT_H_TL - 1) / OPJ_MTL_DWT_H_TL, 1)
                         threadsPerThreadgroup:
                     MTLSizeMake(OPJ_MTL_DWT_H_NTP, OPJ_MTL_DWT_H_TL, 1)];

                    /* Columns: scratch -> plane */
                    p.n = rh;
                    p.sn = opj_mtl_dwt_rh(c, r - 1);
                    p.cas = (uint32_t)(c->res[r][1] % 2);
                    p.nlines = rw;
                    [enc setComputePipelineState:s.psoV];
                    [enc setBuffer:ctx.scratch offset:0 atIndex:0];
                    [enc setBuffer:plane offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc dispatchThreadgroups:
                     MTLSizeMake((rw + OPJ_MTL_DWT_V_TL - 1) / OPJ_MTL_DWT_V_TL,
                                 (rh + OPJ_MTL_DWT_V_TP - 1) / OPJ_MTL_DWT_V_TP, 1)
                         threadsPerThreadgroup:
                     MTLSizeMake(OPJ_MTL_DWT_V_TL, OPJ_MTL_DWT_V_NTP, 1)];
                }
            }
            [enc endEncoding];
            if (ok) {
                [cb commit];
                if (opj_mtl_wait(cb) && !g_dwt_debug_fail) {
                    ret = 1;
                    atomic_fetch_add(&g_dwt_comps, (uint64_t)planes.count);
                    if (gpu_s) {
                        *gpu_s = cb.GPUEndTime - cb.GPUStartTime;
                    }
                } else {
                    ret = -1;
                }
            }
            /* else: never committed, the planes are untouched */
        }
        @synchronized(s) {
            [s.freeCtxs addObject:ctx];
        }
    }
    return ret;
}
