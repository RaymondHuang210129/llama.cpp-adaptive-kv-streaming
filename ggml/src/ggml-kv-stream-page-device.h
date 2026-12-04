#pragma once

#include "ggml-kv-stream-device.h"
#include "ggml-kv-stream-pages.h"

struct ggml_kv_stream_page_receipt {
    size_t first = 0, end = 0, pages = 0, metadata_bytes = 0;
    uint32_t native_blocks = 0, launched_blocks = 0;
};

// Separate optional extension; the existing partial-attention callback layout remains unchanged.
struct ggml_kv_stream_page_ops {
    uint32_t version = 1;
    // Prime executable resources before sizing the arena. Unsupported requests retain native execution.
    bool (*prepare)(ggml_backend_t, const ggml_kv_stream_attention_request &) = nullptr;
    bool (*supports)(ggml_backend_t, const ggml_tensor *) = nullptr;
    // Source producers must be ordered before this enqueue. Both leases and the plan survive its GPU readers.
    // Metadata borrows idle gather staging. Rejection queues no work and preserves output and receipt.
    bool (*execute)(ggml_backend_t, const ggml_tensor *, ggml_backend_memory_lease_t native_workspace,
        ggml_backend_memory_lease_t metadata_workspace, const ggml_kv_stream_resume_plan &,
        ggml_kv_stream_page_plan_t, ggml_kv_stream_page_receipt &) = nullptr;
};
using ggml_kv_stream_page_ops_get = const ggml_kv_stream_page_ops * (*)();

GGML_API const ggml_kv_stream_page_ops * ggml_kv_stream_page_ops_query(ggml_backend_t backend);
