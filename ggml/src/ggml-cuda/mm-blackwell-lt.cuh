#pragma once

#include "common-context.cuh"

bool ggml_cuda_should_use_blackwell_lt(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

bool ggml_cuda_mul_mat_blackwell_lt(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

bool ggml_cuda_mul_mat_blackwell_lt_swiglu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu);
