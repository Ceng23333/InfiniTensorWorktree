#!/usr/bin/env python3
"""R5-C: apply takeover-3's async paged_caching hunks (INFINILM_PAGED_ASYNC, default ON) to the reconstructed tree.
Hunks-only replay of t4_stage_paged.sh's patch body (backup/restore tails stripped). Anchors assert exactly-once."""
import sys
p = sys.argv[1]; s = open(p).read()
if "INFINILM_PAGED_ASYNC" in s:
    print("already patched"); sys.exit(0)
# 1) async copy helper: cudaMemcpyAsync on the current ATen stream (aligned to infinicore's stream by the GEMM path).
old_copy = '''    const cudaError_t error = cudaMemcpy(
        output.data_ptr(),
        tensor->data(),
        tensor->nbytes(),
        cudaMemcpyDefault);
    if (error != cudaSuccess) {'''
new_copy = '''    cudaError_t error;
    if (paged_async()) {
        // Takeover-3 (replayed on tj-189 2026-12-03): async staging on the ATen stream (aligned with the
        // InfiniCore stream by set_aten_stream_to_infinicore). The blocking cudaMemcpy executes eagerly during
        // graph capture (unrecorded) while the index_copy_ IS recorded -> every replay writes capture-time K/V
        // -> hollow decode graph. Async + aligned = recorded = correct replay.
        error = cudaMemcpyAsync(
            output.data_ptr(),
            tensor->data(),
            tensor->nbytes(),
            cudaMemcpyDefault,
            at::cuda::getCurrentCUDAStream());
    } else {
        error = cudaMemcpy(
            output.data_ptr(),
            tensor->data(),
            tensor->nbytes(),
            cudaMemcpyDefault);
    }
    if (error != cudaSuccess) {'''
assert s.count(old_copy) == 1, f"copy anchor count {s.count(old_copy)}"; s = s.replace(old_copy, new_copy)
# 2) the flag
old_guard = '''at::Tensor to_contiguous_aten_copy(const char *name, const Tensor &tensor) {'''
new_guard = '''// INFINILM_PAGED_ASYNC=1 (default 1): async KV-cache staging without the per-layer stream drain.
inline bool paged_async() {
    static const bool v = [] { const char *e = std::getenv("INFINILM_PAGED_ASYNC"); return e == nullptr || std::string(e) != "0"; }();
    return v;
}

at::Tensor to_contiguous_aten_copy(const char *name, const Tensor &tensor) {'''
assert s.count(old_guard) == 1, f"guard anchor count {s.count(old_guard)}"; s = s.replace(old_guard, new_guard)
# 3) align the ATen stream with infinicore's in run_impl, and make the final drain opt-in
old_run = '''    const auto device = k_cache->device();
    const c10::cuda::CUDAGuard device_guard(device.index());
    trace(
        "begin",'''
new_run = '''    const auto device = k_cache->device();
    const c10::cuda::CUDAGuard device_guard(device.index());
    if (paged_async()) {
        adaptor::set_aten_stream_to_infinicore();
    }
    trace(
        "begin",'''
assert s.count(old_run) == 1, f"run anchor count {s.count(old_run)}"; s = s.replace(old_run, new_run)
old_sync = '''    flat_v_cache.index_copy_(0, slots, value_aten);
    at::cuda::getCurrentCUDAStream().synchronize();'''
new_sync = '''    flat_v_cache.index_copy_(0, slots, value_aten);
    if (!paged_async()) {
        at::cuda::getCurrentCUDAStream().synchronize();
    }'''
assert s.count(old_sync) == 1, f"sync anchor count {s.count(old_sync)}"; s = s.replace(old_sync, new_sync)
if "#include <cstdlib>" not in s:
    assert s.count("#include <cstdio>") >= 1, "cstdio include anchor"
    s = s.replace("#include <cstdio>", "#include <cstdio>\n#include <cstdlib>", 1)
open(p, "w").write(s); print("patched paged_caching_mars_aten.cc (INFINILM_PAGED_ASYNC)")

