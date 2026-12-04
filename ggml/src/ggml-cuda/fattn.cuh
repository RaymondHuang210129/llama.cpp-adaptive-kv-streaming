#include "common.cuh"
#include "kv-stream-span.h"
#include "kv-stream-attention-plan.h"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
struct ggml_backend_operator_workspace;
bool ggml_cuda_flash_attn_ext_workspace_plan(ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,ggml_backend_operator_workspace & output);
bool ggml_cuda_flash_attn_ext_mma_prefill_bound(ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst, size_t & bytes, bool resumable=false);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

// Adapt the existing stock selector without another architecture preference table.
ggml_cuda_kv_stream_kernel_family ggml_cuda_flash_attn_ext_kernel_family(int device, const ggml_tensor * dst);
size_t ggml_cuda_flash_attn_ext_selected_alloc_size(ggml_cuda_kv_stream_kernel_family family, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_selected(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_kv_stream_kernel_family family);

// Return caller-owned device scratch required by one span-aware F16 MMA launch.
size_t ggml_cuda_flash_attn_ext_mma_f16_spans_workspace(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst, size_t spans);
bool ggml_cuda_flash_attn_ext_mma_f16_spans_requirements(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst, size_t spans,
        ggml_cuda_kv_stream_workspace_requirements & output, ggml_cuda_kv_stream_plan_status * failure = nullptr);
bool ggml_cuda_flash_attn_ext_mma_f16_resume_requirements(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst,
        ggml_cuda_kv_stream_workspace_requirements & output, ggml_cuda_kv_stream_plan_status * failure = nullptr);
struct ggml_kv_stream_resume_plan;
bool ggml_cuda_flash_attn_ext_mma_f16_resume_plan(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst, ggml_kv_stream_resume_plan & output);
bool ggml_cuda_flash_attn_ext_mma_f16_resume(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cuda_kv_span * spans, size_t count, void * workspace, size_t workspace_bytes,
        size_t first, size_t end, size_t active);
struct ggml_kv_stream_page_plan_view;
bool ggml_cuda_flash_attn_ext_mma_f16_pages(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * workspace, size_t workspace_bytes,
        const ggml_kv_stream_page_plan_view & view, void * metadata, size_t metadata_bytes, uint32_t & launched);
// Execute the stock F16 MMA topology over an ordered logical K/V span table.
bool ggml_cuda_flash_attn_ext_mma_f16_spans(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cuda_kv_span * spans, size_t count,
        void * workspace, size_t workspace_bytes);

bool ggml_cuda_flash_attn_ext_mma_convert_rows(
        ggml_backend_cuda_context & ctx, ggml_type type,
        const char * source, half * destination, int rows, int64_t source_stride, int64_t destination_stride,
        bool contiguous);
bool ggml_cuda_flash_attn_ext_mma_convert_rows(
        ggml_backend_cuda_context & ctx, ggml_type type,
        const char * source, half * destination, int rows, int64_t source_stride, int64_t destination_stride,
        bool contiguous, int width);
