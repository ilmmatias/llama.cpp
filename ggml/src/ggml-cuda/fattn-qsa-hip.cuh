#pragma once

#include "common.cuh"
#include "common-context.cuh"

bool ggml_cuda_flash_attn_ext_qsa_hip_supported(const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_qsa_hip(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
