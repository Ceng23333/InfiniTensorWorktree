#pragma once

#include "../../device.hpp"
#include "../../graph/graph.hpp"
#include "../common/op.hpp"

#include <infiniccl/infiniccl.h>

namespace infinicore::op::distributed {
class AllReduce : public graph::GraphOperator {
public:
    AllReduce(Tensor output, const Tensor &input, infinicclRedOp_t op, infinicclComm_t communicator);
    ~AllReduce();
    void run() const override;
    bool is_device_graph_capture_safe() const override;
    static void execute(Tensor output, const Tensor &input, infinicclRedOp_t op, infinicclComm_t communicator);

private:
    void *planned_meta_;
    bool device_graph_capture_safe_;
};

// Platform collective hook (e.g. torch ProcessGroupHCCL registered by the engine).
// Receives the communicator handle and an in-place buffer description; returns true
// when it performed the reduction. While registered, AllReduce is device-graph
// capture-safe on Mars.
using AllReduceHook = bool (*)(void *communicator, void *data, const int64_t *sizes, int64_t ndim, int dtype, int device_index);
void set_mars_allreduce_hook(AllReduceHook hook);
// Whether the registered hook is safe to embed in a replayed device graph. MEAR sets false:
// replayed graphs drop all remote accesses on this platform, so its collectives must run as
// eager host segments between captured compute segments (AR_SPLIT shape).
void set_mars_allreduce_hook_capture_safe(bool safe);
bool mars_allreduce_hook_present();

Tensor allreduce(const Tensor &input, infinicclRedOp_t op, infinicclComm_t communicator);
void allreduce_(Tensor output, const Tensor &input, infinicclRedOp_t op, infinicclComm_t communicator);

} // namespace infinicore::op::distributed
