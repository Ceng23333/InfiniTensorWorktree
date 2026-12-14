// _m9dist — guest pybind transport for M9 TP collectives (Design 1).
//
// Wraps infinicore::op::distributed (the GraphOperator path — capture-safe
// ops, no DT/OP hand-tables) and infiniccl comm init in C++:
//   - context::setDevice(Device(kMars, dev)) BEFORE infinicclCommInitRank
//     (kills the F-M9-10 mangled-symbol fragility)
//   - ptr-level signatures: from_blob inside the module (no cross-module
//     pybind casters; deliberate per escalation discipline)
//   - py::value_error on any infinicclResult != 0 with the return_status.h
//     mapping
//
// Surface: get_unique_id, comm_init_rank, comm_destroy, allreduce_into,
// allgather_into, reduce_scatter_into, str_result, abi_fingerprint.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <infiniccl/infiniccl.h>
#include <infinicore/tensor.hpp>
#include <infinicore/dtype.hpp>
#include <infinicore/device.hpp>
#include <infinicore/ops/distributed/allreduce.hpp>
#include <infinicore/ops/distributed/allgather.hpp>
#include <infinicore/ops/distributed/reduce_scatter.hpp>

#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace infinicore;

static const char *kResultNames[] = {
    "infinicclSuccess", "infinicclUnhandledError", "infinicclSystemError",
    "infinicclInternalError", "infinicclInvalidArgument",
    "infinicclInvalidUsage", "infinicclRemoteError", "infinicclInProgress",
    "infinicclNotSupported"};

static std::string str_result(int rc) {
  std::string s = std::to_string(rc) + " (";
  s += (rc >= 0 && rc < 9) ? kResultNames[rc] : "UNKNOWN";
  s += ")";
  return s;
}

#define CHECK_INFINI(expr)                                                     \
  do {                                                                         \
    infinicclResult_t _rc = (expr);                                            \
    if (_rc != infinicclSuccess) {                                             \
      throw py::value_error(std::string(#expr) + " -> " + str_result(_rc));    \
    }                                                                          \
  } while (0)

static DataType parse_dtype(const std::string &s) {
  if (s == "bfloat16") return DataType::kBFloat16;
  if (s == "float16" || s == "half") return DataType::kFloat16;
  if (s == "float32" || s == "float") return DataType::kFloat32;
  if (s == "float64" || s == "double") return DataType::kFloat64;
  if (s == "int32") return DataType::kInt32;
  if (s == "int64") return DataType::kInt64;
  throw py::value_error("unsupported dtype " + s);
}

static infinicclRedOp_t parse_op(const std::string &s) {
  if (s == "sum") return infinicclSum;
  if (s == "prod") return infinicclProd;
  if (s == "max") return infinicclMax;
  if (s == "min") return infinicclMin;
  if (s == "avg") return infinicclAvg;
  throw py::value_error("unsupported redop " + s);
}

static Tensor blob(void *ptr, const std::vector<size_t> &shape,
                   const std::string &dtype, int64_t device_id) {
  Device dev(Device::Type::kMars, device_id);
  return Tensor::from_blob(ptr, Shape(shape.begin(), shape.end()),
                           parse_dtype(dtype), dev);
}

// F-M9-17: infinicore context::setDevice is NOT thread-safe — concurrent
// calls from 4 rank threads deadlock the HCCL bootstrap rendezvous. Use the
// raw infini::rt::runtime::SetDevice (dlsym; the symbol the ctypes path
// proved thread-safe on this build) for the pre-init device selection.
static void rt_set_device(int64_t device_id) {
  static void *(*fn)(int) = nullptr;
  if (!fn) {
    void *handle = dlopen("libinfinirt.so", RTLD_NOW | RTLD_GLOBAL);
    if (!handle)
      throw py::value_error(std::string("dlopen libinfinirt.so: ") +
                            dlerror());
    fn = (void *(*)(int))dlsym(handle, "_ZN6infini2rt7runtime9SetDeviceEi");
    if (!fn)
      throw py::value_error(std::string("dlsym SetDevice: ") + dlerror());
  }
  fn((int)device_id);
}

// ---------------------------------------------------------------- module

// warm_device: infinicore context::setDevice (serial use ONLY — builds the
// per-device infinicore runtime incl. hcblas; thread-unsafe, F-M9-17).
static void warm_device(int64_t device_id) {
  context::setDevice(Device(Device::Type::kMars, device_id));
}

PYBIND11_MODULE(_m9dist, m) {
  m.doc() = "M9 guest pybind transport over infinicore::op::distributed";
  m.attr("__version__") = "0.1.0";
#ifdef M9DIST_ABI_FP
  m.attr("abi_fingerprint") = M9DIST_ABI_FP;
#else
  m.attr("abi_fingerprint") = "unknown";
#endif
  m.def("str_result", &str_result, "map an infinicclResult to a string");
  m.def("warm_device", &warm_device, py::arg("device_id"));

  m.def("get_unique_id",
        [](int64_t device_id) {
          rt_set_device(device_id);
          infinicclUniqueId uid;
          CHECK_INFINI(infinicclGetUniqueId(&uid));
          return py::bytes(uid.internal, INFINICCL_UNIQUE_ID_BYTES);
        },
        py::arg("device_id") = 0,
        py::call_guard<py::gil_scoped_release>());

  m.def("comm_init_rank",
        [](int64_t nranks, const std::string &uid_blob, int64_t rank,
           int64_t device_id) {
          if ((size_t)uid_blob.size() != INFINICCL_UNIQUE_ID_BYTES)
            throw py::value_error("uid blob must be " +
                                  std::to_string(INFINICCL_UNIQUE_ID_BYTES) +
                                  " bytes, got " +
                                  std::to_string(uid_blob.size()));
          // F-M9-10 in C++: setDevice BEFORE CommInitRank
          rt_set_device(device_id);
          infinicclUniqueId uid;
          std::memcpy(uid.internal, uid_blob.data(),
                      INFINICCL_UNIQUE_ID_BYTES);
          infinicclComm_t comm = nullptr;
          CHECK_INFINI(infinicclCommInitRank(&comm, (int)nranks, uid,
                                             (int)rank));
          return (uint64_t)(uintptr_t)comm;
        },
        py::arg("nranks"), py::arg("uid"), py::arg("rank"),
        py::arg("device_id"),
        py::call_guard<py::gil_scoped_release>());

  m.def("comm_destroy",
        [](uint64_t handle) {
          CHECK_INFINI(infinicclCommDestroy((infinicclComm_t)(uintptr_t)handle));
          return true;
        },
        py::arg("comm"),
        py::call_guard<py::gil_scoped_release>());

  m.def("allreduce_into",
        [](uint64_t out_ptr, uint64_t in_ptr, const std::vector<size_t> &shape,
           const std::string &dtype, uint64_t comm_handle,
           const std::string &op, int64_t device_id) {
          infinicclComm_t comm = (infinicclComm_t)(uintptr_t)comm_handle;
          op::distributed::allreduce_(
              blob((void *)(uintptr_t)out_ptr, shape, dtype, device_id),
              blob((void *)(uintptr_t)in_ptr, shape, dtype, device_id),
              parse_op(op), comm);
          return true;
        },
        py::arg("out_ptr"), py::arg("in_ptr"), py::arg("shape"),
        py::arg("dtype"), py::arg("comm"), py::arg("op") = "sum",
        py::arg("device_id") = 0,
        py::call_guard<py::gil_scoped_release>());

  m.def("allgather_into",
        [](uint64_t out_ptr, uint64_t in_ptr, const std::vector<size_t> &shape,
           const std::string &dtype, uint64_t comm_handle,
           int64_t device_id) {
          infinicclComm_t comm = (infinicclComm_t)(uintptr_t)comm_handle;
          op::distributed::allgather_(
              blob((void *)(uintptr_t)out_ptr, shape, dtype, device_id),
              blob((void *)(uintptr_t)in_ptr, shape, dtype, device_id), comm);
          return true;
        },
        py::arg("out_ptr"), py::arg("in_ptr"), py::arg("shape"),
        py::arg("dtype"), py::arg("comm"), py::arg("device_id") = 0,
        py::call_guard<py::gil_scoped_release>());

  m.def("reduce_scatter_into",
        [](uint64_t out_ptr, uint64_t in_ptr,
           const std::vector<size_t> &in_shape,
           const std::vector<size_t> &out_shape, const std::string &dtype,
           uint64_t comm_handle, const std::string &op, int64_t device_id) {
          infinicclComm_t comm = (infinicclComm_t)(uintptr_t)comm_handle;
          op::distributed::reduce_scatter_(
              blob((void *)(uintptr_t)out_ptr, out_shape, dtype, device_id),
              blob((void *)(uintptr_t)in_ptr, in_shape, dtype, device_id),
              parse_op(op), comm);
          return true;
        },
        py::arg("out_ptr"), py::arg("in_ptr"), py::arg("in_shape"),
        py::arg("out_shape"), py::arg("dtype"), py::arg("comm"),
        py::arg("op") = "sum", py::arg("device_id") = 0,
        py::call_guard<py::gil_scoped_release>());
}
