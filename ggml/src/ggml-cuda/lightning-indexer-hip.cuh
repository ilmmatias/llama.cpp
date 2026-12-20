#pragma once

#include "common.cuh"
#include "common-context.cuh"

bool ggml_cuda_lightning_indexer_hip(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
