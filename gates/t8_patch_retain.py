#!/usr/bin/env python3
"""R5-D patch: make ATen temporaries created inside captured Mars ops outlive the graph, and record the MoE copy-back.
Anchored, assert-once. Files: aten_adaptor.hpp, moe_fused_dense_mars.cc, paged_caching_mars_aten.cc"""
import sys
C = sys.argv[1]  # .../InfiniLM/csrc
def patch(path, pairs, includes=()):
    s = open(path).read()
    for old, new in pairs:
        n = s.count(old)
        assert n == 1, f"{path}: anchor count {n} for: {old[:60]!r}"
        s = s.replace(old, new)
    for inc in includes:
        if inc not in s:
            s = s.replace('#include "', f'{inc}\n#include "', 1)
    open(path, "w").write(s); print("patched", path.split("/")[-1])

# 1) adaptor: graph-scoped ATen keep-alive (header-only; one list per thread; bounded by the number of captures)
patch(f"{C}/infinicore/include/infinicore/adaptor/aten_adaptor.hpp", [(
'''void set_aten_stream_to_infinicore();''',
'''void set_aten_stream_to_infinicore();

// ATen temporaries created while a device graph is recording must outlive the graph. Under InfiniRT's raw
// capture the caching allocator is NOT in capture mode, so a temporary freed when the op returns is recycled
// and the replayed kernels / recorded copies touch foreign memory (tj-189, 2026-12-03: hollow decode graph).
// Retain them for the process lifetime: one set per capture session, a few MB at most.
inline void retain_for_graph(const at::Tensor &t) {
    static thread_local std::vector<at::Tensor> keep;
    keep.push_back(t);
}''')], includes=("#include <vector>",))

# 2) hcop MoE runner: record the copy-back (async, aligned stream) and retain `result`
patch(f"{C}/infinicore/src/ops/moe_fused_dense/moe_fused_dense_mars.cc", [(
'''    const size_t nbytes = result.numel() * result.element_size();
    const cudaError_t copy_status = cudaMemcpy(
        output.data_ptr(),
        result.data_ptr(),
        nbytes,
        cudaMemcpyDeviceToDevice);''',
'''    const size_t nbytes = result.numel() * result.element_size();
    // Under stream capture a blocking cudaMemcpy executes eagerly (unrecorded) and `result` (ATen pool) is recycled
    // when run() returns: at replay the recorded kernels write into foreign memory and the layer output is never
    // refreshed (hollow decode graph on hpcc 3.9 / torch 2.10). Record an async copy on the aligned stream and
    // retain `result` for the graph's lifetime. In eager mode the same async copy is stream-ordered (the next
    // InfiniCore op is enqueued on this stream) and the caching allocator frees `result` stream-aware.
    if (infinicore::context::isGraphRecording()) {
        adaptor::retain_for_graph(result);
    }
    const cudaError_t copy_status = cudaMemcpyAsync(
        output.data_ptr(),
        result.data_ptr(),
        nbytes,
        cudaMemcpyDeviceToDevice,
        at::cuda::getCurrentCUDAStream());''')],
    includes=("#include \"infinicore/context/context.hpp\"", "#include <ATen/cuda/CUDAContext.h>"))

# 3) paged_caching: retain the staged copies (the recorded async copies + index_copy_ revisit these addresses on every replay)
patch(f"{C}/infinicore/src/ops/paged_caching/paged_caching_mars_aten.cc", [(
'''    cudaError_t error;
    if (paged_async()) {''',
'''    if (infinicore::context::isGraphRecording()) {
        adaptor::retain_for_graph(output); // replayed async copy + index_copy_ revisit this address
    }
    cudaError_t error;
    if (paged_async()) {'''), (
'''    auto slots = to_contiguous_aten_copy("slot_mapping", slot_mapping)
                     .to(at::kLong);''',
'''    auto slots = to_contiguous_aten_copy("slot_mapping", slot_mapping)
                     .to(at::kLong);
    if (infinicore::context::isGraphRecording()) {
        adaptor::retain_for_graph(slots);
    }''')],
    includes=("#include \"infinicore/context/context.hpp\"",))
print("R5-D patch applied")

