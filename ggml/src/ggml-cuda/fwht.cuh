#pragma once

#include "common-context.cuh"

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op);

// Returns whether the Fast Walsh-Hadamard transform could be used.
bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst);

bool ggml_cuda_op_fwht_set_rows_supported(const ggml_tensor * fwht, const ggml_tensor * set_rows);
void ggml_cuda_op_fwht_set_rows_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * fwht, ggml_tensor * set_rows);

bool ggml_cuda_op_rope_fwht_supported(const ggml_tensor * rope, const ggml_tensor * fwht);
void ggml_cuda_op_rope_fwht_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * rope, ggml_tensor * fwht);

bool ggml_cuda_op_rope_fwht_set_rows_supported(const ggml_tensor * rope, const ggml_tensor * fwht, const ggml_tensor * set_rows);
void ggml_cuda_op_rope_fwht_set_rows_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * rope, const ggml_tensor * fwht, ggml_tensor * set_rows);
