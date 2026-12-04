#pragma once
#include "llama-kv-stream-policy.h"

struct llama_kv_stream_aggregate_requirements {
    size_t active_tokens=0;
    std::vector<size_t> role_tokens;
    std::vector<size_t> owner_first;
    std::vector<size_t> owner_pages;
};
struct llama_kv_stream_aggregate_layout {
    llama_kv_stream_aggregate_requirements requirements;
    llama_kv_stream_policy_layout storage;
    // Request-major owners, then cache-local layers within each owner.
    std::vector<std::vector<llama_kv_stream_policy_layer>> owners;
};

struct llama_kv_stream_resident_move {
    size_t source = 0, destination = 0, bytes = 0;
};
// Order-preserving resident layouts can move left in ascending order and right in descending order.
// Reject overflow, overlapping logical ranges or permutations before changing output.
bool llama_kv_stream_resident_moves_order(size_t capacity, const std::vector<llama_kv_stream_resident_move> & moves,
        std::vector<llama_kv_stream_resident_move> & output);
// Caller quiesces users, retains both disjoint buffers and dirties the affected mirror before execution.
// Validate before copying, reuse existing scratch for overlaps, and complete work before returning.
bool llama_kv_stream_resident_moves_apply(ggml_backend_t backend, ggml_backend_buffer_t pool,
        ggml_backend_buffer_t scratch, const std::vector<llama_kv_stream_resident_move> & moves);

// Count storage padding at fragment boundaries; the scalar policy sees only the combined extent.
bool llama_kv_stream_aggregate_requirements_make(const std::vector<uint32_t> & role_layers,
        const std::vector<size_t> & owner_tokens,llama_kv_stream_aggregate_requirements & output);
// Slice the scalar policy's resident planes without moving authoritative host histories.
bool llama_kv_stream_aggregate_layout_make(const llama_kv_stream_policy_config & config,
        const llama_kv_stream_policy_state & state,const std::vector<uint32_t> & role_layers,
        const std::vector<size_t> & owner_tokens,llama_kv_stream_aggregate_layout & output);
// Prefer complete residency for named roles when the existing quota and ring permit it.
bool llama_kv_stream_aggregate_layout_make(const llama_kv_stream_policy_config & config,
        const llama_kv_stream_policy_state & state,const std::vector<uint32_t> & role_layers,
        const std::vector<size_t> & owner_tokens,llama_kv_stream_aggregate_layout & output,
        const std::vector<uint32_t> & resident_roles);
// Preserve requested prefetch headroom after concentration, without changing the
// pool, ring, mean residency, or the streamed page count of any cache role.
bool llama_kv_stream_aggregate_prefetch_layout(const llama_kv_stream_policy_config & config,
        llama_kv_stream_policy_state & state,const std::vector<uint32_t> & role_layers,
        const std::vector<size_t> & owner_tokens,llama_kv_stream_aggregate_layout & output,
        const std::vector<uint32_t> & resident_roles = {});
