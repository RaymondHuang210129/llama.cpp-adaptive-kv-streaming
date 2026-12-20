#pragma once

#include <cstdint>

struct ggml_tensor;
struct ggml_backend_cuda_context;

// The ordinary native SWA operator already owns its bounded, device-resident KV.
// Unsupported shapes/builds keep the original operator and conversion allocation.
uint32_t ggml_cuda_fattn_gemma_swa_columns(int device, const ggml_tensor * op);
const void * ggml_cuda_fattn_gemma_swa_kernel(uint32_t columns, bool contiguous);
bool ggml_cuda_fattn_gemma_swa(ggml_backend_cuda_context & ctx, ggml_tensor * op);
