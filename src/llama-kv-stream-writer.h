#pragma once

#include "llama-kv-stream-resident.h"
#include "llama-memory-completion.h"

struct llama_kv_stream_writer_completion {
    std::unique_ptr<llama_memory_completion> device;
    std::unique_ptr<llama_memory_completion> host;
};

// Internal bounded SET_ROWS executor. Its owner retains the scratch lease and drains before reconfiguration.
class llama_kv_stream_writer {
public:
    ~llama_kv_stream_writer();
    // Quote one bounded page/microbatch tile with backend allocation padding for both encodings and indices.
    static bool requirements(ggml_backend_buffer_type_t type, const ggml_kv_stream_shape & shape,
            size_t max_rows, size_t & bytes);
    static std::unique_ptr<llama_kv_stream_writer> create(ggml_backend_t backend, ggml_backend_buffer_t buffer,
            size_t scratch_bytes, const ggml_kv_stream_shape & shape, size_t max_rows);
    bool accepts(const ggml_tensor * source, bool value) const;
    bool matches_shape(const ggml_kv_stream_shape & shape) const noexcept;
    bool matches_backend(ggml_backend_t backend) const noexcept;
    size_t maximum_rows() const noexcept;
    // Reserve routed-download handles before admitting a group, not during its first write.
    bool prepare_routed();
    bool generate_async(const ggml_tensor * source, bool value, void * host,
            const std::function<bool(const ggml_tensor *, size_t, size_t)> & publish,
            llama_kv_stream_writer_completion & completion);
    // Preserve native encoding tiles; split only downloads across consecutive registrations of one host plane.
    // Destination owners remain retained until release_completed() or draining destruction.
    bool generate_async_registered(const ggml_tensor * source, bool value,
            const std::vector<llama_kv_stream_host_range> & destinations,
            const std::function<bool(const ggml_tensor *, size_t, size_t)> & publish,
            llama_kv_stream_writer_completion & completion);
    // Destinations follow native encoded row order and may belong to disjoint slot histories.
    bool generate_async_routed(const ggml_tensor * source, bool value,
            const std::vector<llama_kv_stream_host_range> & destinations,
            const std::function<bool(const ggml_tensor *, size_t, size_t)> & publish,
            llama_kv_stream_writer_completion & completion);
    // Queue private-host download and optional D2D publication; drain before scratch reuse.
    bool generate(const ggml_tensor * source, bool value, void * host,
            const std::function<bool(const ggml_tensor *, size_t, size_t)> & publish);
    llama_kv_stream_write_stats stats() const;
    // Call only after returned host completion established all queued writer work.
    void release_completed() noexcept;

private:
    llama_kv_stream_writer() = default;
    struct implementation;
    std::unique_ptr<implementation> impl;
    bool generate_async_impl(const ggml_tensor * source, bool value, void * host,
            const std::vector<llama_kv_stream_host_range> * destinations,
            const std::function<bool(const ggml_tensor *, size_t, size_t)> & publish,
            llama_kv_stream_writer_completion & completion, bool routed = false);
};
