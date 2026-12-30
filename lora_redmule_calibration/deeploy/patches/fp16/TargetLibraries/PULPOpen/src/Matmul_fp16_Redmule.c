// SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
//
// SPDX-License-Identifier: Apache-2.0
//
// RedMulE in FP16 (compute mode 3, 2-byte elements). Same register interface as
// Matmul_fp32_Redmule.c, which uses mode 4 (FP32).

#include "DeeployPULPMath.h"

#define REDMULE_FP16_BASE_ADDR 0x10201C00
#define REDMULE_FP16_MODE 3

static inline void redmule_fp16_run(const void *x, const void *w,
                                    const void *y, void *z, uint32_t M,
                                    uint32_t N, uint32_t O) {
  volatile uint32_t *reg = (volatile uint32_t *)REDMULE_FP16_BASE_ADDR;
  reg[0] = M;                   // 0x00 M
  reg[1] = N;                   // 0x04 N (inner dimension)
  reg[2] = O;                   // 0x08 K (output columns)
  reg[3] = (uint32_t)(uintptr_t)x; // 0x0C X
  reg[4] = (uint32_t)(uintptr_t)y; // 0x10 Y (accumulator input)
  reg[5] = (uint32_t)(uintptr_t)z; // 0x14 Z (output)
  reg[6] = (uint32_t)(uintptr_t)w; // 0x18 W
  reg[7] = REDMULE_FP16_MODE;   // 0x1C compute mode
  (void)reg[8];                 // 0x20 trigger
  (void)reg[10];                // 0x28 wait for completion
}

void Gemm_fp16_fp16_fp16_fp16_Redmule(const float16_t *__restrict__ pSrcA,
                                      const float16_t *__restrict__ pSrcB,
                                      const float16_t *pBias, float16_t *pDstY,
                                      uint32_t M, uint32_t N, uint32_t O) {
  redmule_fp16_run(pSrcA, pSrcB, pBias, pDstY, M, N, O);
}

void MatMul_fp16_fp16_fp16_Redmule(const float16_t *__restrict__ pSrcA,
                                   const float16_t *__restrict__ pSrcB,
                                   float16_t *pDstY, uint32_t M, uint32_t N,
                                   uint32_t O) {
  uint16_t *y = (uint16_t *)pDstY; // +0.0 in FP16 is all-zero bits
  for (uint32_t i = 0; i < M * O; i++) {
    y[i] = 0;
  }
  redmule_fp16_run(pSrcA, pSrcB, pDstY, pDstY, M, N, O);
}
