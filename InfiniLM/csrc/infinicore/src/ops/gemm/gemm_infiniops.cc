#include "infinicore/ops/gemm.hpp"

#ifdef ENABLE_INFINIOPS_API
#include "../infiniops_impl.hpp"

#include <optional>

namespace infinicore::op::gemm_impl::infiniops {
namespace {

using TensorMeta = ::infinicore::op::infiniops::TensorMeta;

struct PlannedMeta {
    TensorMeta c, a, b;
    graph::GraphTensor c_tensor, a_tensor, b_tensor;
    float alpha, beta;
};

} // namespace

void *plan(Tensor c, const Tensor &a, const Tensor &b, float alpha, float beta) {
    INFINICORE_ASSERT(::infinicore::op::infiniops::isSupportedDevice(c->device().type()));
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(c, a, b);

    return new PlannedMeta{
        TensorMeta(c),
        TensorMeta(a),
        TensorMeta(b),
        graph::GraphTensor(c),
        graph::GraphTensor(a),
        graph::GraphTensor(b),
        alpha,
        beta};
}

void run(void *planned_meta) {
    auto planned = reinterpret_cast<PlannedMeta *>(planned_meta);

    infini::ops::Handle handle;
    handle.set_stream(context::getStream());
    auto config = ::infinicore::op::infiniops::defaultConfigForDevice<infini::ops::Gemm>(
        planned->c.device.type());

    infini::ops::Gemm::Call(
        handle,
        config,
        planned->a.tensor(planned->a_tensor),
        planned->b.tensor(planned->b_tensor),
        std::optional<infini::ops::Tensor>{},
        std::optional<float>{planned->alpha},
        std::optional<float>{planned->beta},
        std::optional<int>{},
        std::optional<int>{},
        planned->c.tensor(planned->c_tensor));
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

static bool registered = []() {
    ::infinicore::op::infiniops::registerSupportedDevices(Gemm::plan_dispatcher(), &plan);
    ::infinicore::op::infiniops::registerSupportedDevices(Gemm::run_dispatcher(), &run);
    ::infinicore::op::infiniops::registerSupportedDevices(Gemm::cleanup_dispatcher(), &cleanup);
    return true;
}();

// Native InfiniOps entry points used by the Mars ATen Gemm wrapper for
// shapes it does not handle (e.g. batched 3D GEMMs).
void *plan_native(Tensor c, const Tensor &a, const Tensor &b, float alpha, float beta) {
    return plan(c, a, b, alpha, beta);
}
void run_native(void *planned_meta) { run(planned_meta); }
void cleanup_native(void **planned_meta_ptr) { cleanup(planned_meta_ptr); }

} // namespace infinicore::op::gemm_impl::infiniops
#endif
