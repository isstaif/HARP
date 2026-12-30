/*
 * SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef __DEEPLOY_MATH_TYPES_HEADER_
#define __DEEPLOY_MATH_TYPES_HEADER_

// PULP-specific floating point types
// FIXME: check compiler for actual types and uncomment
// FP16 is a storage type here: RedMulE computes on it; the cores only move it (and compare via float).
typedef __fp16 float16_t;
// typedef float16alt bfloat16_t;

#endif //__DEEPLOY_MATH_TYPES_HEADER_
