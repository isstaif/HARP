# ----------------------------------------------------------------------
#
# File: MatMul.py.py
#
# Last edited: 27.01.2025
#
# Copyright (C) 2023, ETH Zurich and University of Bologna.
#
# Author: Run Wang, ETH Zurich
#
# ----------------------------------------------------------------------
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the License); you may
# not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an AS IS BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the Licens
from Deeploy.DeeployTypes import NodeTemplate

# RedMulE computes Z = X*W + Y, so a plain MatMul needs Y = 0. MatMul_fp32_fp32_fp32_Redmule zeroes
# the output on core 0 alone (M*O stores) before starting RedMulE, which dominates small-K matmuls.
# Here every core zeroes its share of the output, then core 0 starts RedMulE through the Gemm kernel
# with the zeroed output as its Y input (same register setup as the MatMul kernel, minus the zeroing).
referenceTemplate = NodeTemplate("""
// Matmul using RedMule hardware accelerator, output zeroed by all cores (Name: ${nodeName}, Op: ${nodeOp})
{
    uint32_t ${nodeName}_core_id = pi_core_id();
    uint32_t ${nodeName}_total = (uint32_t)(${batch}) * (uint32_t)(${M}) * (uint32_t)(${O});
    uint32_t ${nodeName}_chunk = (${nodeName}_total + NUM_CORES - 1) / NUM_CORES;
    uint32_t ${nodeName}_start = ${nodeName}_core_id * ${nodeName}_chunk;
    uint32_t ${nodeName}_end = ${nodeName}_start + ${nodeName}_chunk;
    if (${nodeName}_end > ${nodeName}_total) ${nodeName}_end = ${nodeName}_total;
    ${data_out_type.typeName} ${nodeName}_out = (${data_out_type.typeName}) ${data_out};
    for (uint32_t i = ${nodeName}_start; i < ${nodeName}_end; i++) {
        ${nodeName}_out[i] = 0;
    }
    pi_cl_team_barrier(0);

    if (${nodeName}_core_id == 0) {
        for(uint32_t b=0; b<${batch}; b++) {
            ${A_type.typeName} batch_A = ${A} + b * ${M} * ${N};
            ${B_type.typeName} batch_B = ${B} + b * ${N} * ${O};
            ${data_out_type.typeName} batch_out = ${data_out} + b * ${M} * ${O};

<% w = data_out_type.referencedType.typeWidth %>
            Gemm_fp${w}_fp${w}_fp${w}_fp${w}_Redmule(
                (const float${w}_t *) batch_A,
                (const float${w}_t *) batch_B,
                (const float${w}_t *) batch_out,
                (float${w}_t *) batch_out,
                ${M},
                ${N},
                ${O}
            );
        }
    }
}
""")
