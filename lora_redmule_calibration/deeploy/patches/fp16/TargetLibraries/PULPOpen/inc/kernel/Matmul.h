/*
 * SPDX-FileCopyrightText: 2020 ETH Zurich and University of Bologna
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef __DEEPLOY_MATH_MATMUL_KERNEL_HEADER_
#define __DEEPLOY_MATH_MATMUL_KERNEL_HEADER_

#include "DeeployPULPMath.h"

void PULP_MatMul_fp32_fp32_fp32_unroll1x7(const float32_t *__restrict__ pSrcA,
                                          const float32_t *__restrict__ pSrcB,
                                          float32_t *__restrict__ pDstY,
                                          uint32_t M, uint32_t N, uint32_t O);

/* RedMulE FP16 (compute mode 3): Z = X * W + Y. Arrays are row-major, Y may alias Z. */
void Gemm_fp16_fp16_fp16_fp16_Redmule(const float16_t *__restrict__ pSrcA,
                                      const float16_t *__restrict__ pSrcB,
                                      const float16_t *pBias, float16_t *pDstY,
                                      uint32_t M, uint32_t N, uint32_t O);
void MatMul_fp16_fp16_fp16_Redmule(const float16_t *__restrict__ pSrcA,
                                   const float16_t *__restrict__ pSrcB,
                                   float16_t *pDstY, uint32_t M, uint32_t N,
                                   uint32_t O);

#endif // __DEEPLOY_MATH_MATMUL_KERNEL_HEADER_
