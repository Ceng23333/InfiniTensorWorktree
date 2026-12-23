#ifndef INFINI_CCL_DEVICES_QY_CASTER_H_
#define INFINI_CCL_DEVICES_QY_CASTER_H_

/*
 * Repro patch (2026-12-11): restored QY cast specializations. The original
 * InfiniCCL pin 960ecca61858 ("QY NCCL") carrying this file was lost; the
 * upstream PR #90 head ships the backend without it. Mirrors
 * devices/nvidia/caster_.cuh — the Denglin DL SDK is CUDA-compatible
 * (cuda_fp16.h / cuda_bf16.h, see devices/qy/data_type_.h).
 */

#include "caster.h"
#include "data_type_.h"

namespace infini::ccl {

template <>
struct HardwareCastImpl<Device::Type::kQy, float, half> {
  __host__ __device__ static float Apply(half x) { return __half2float(x); }
};

template <>
struct HardwareCastImpl<Device::Type::kQy, half, float> {
  __host__ __device__ static half Apply(float x) { return __float2half_rn(x); }
};

template <>
struct HardwareCastImpl<Device::Type::kQy, float, __nv_bfloat16> {
  __host__ __device__ static float Apply(__nv_bfloat16 x) {
    return __bfloat162float(x);
  }
};

template <>
struct HardwareCastImpl<Device::Type::kQy, __nv_bfloat16, float> {
  __host__ __device__ static __nv_bfloat16 Apply(float x) {
    return __float2bfloat16(x);
  }
};

template <>
struct HardwareCastImpl<Device::Type::kQy, __nv_bfloat16, int> {
  __host__ __device__ static __nv_bfloat16 Apply(int x) {
    return __float2bfloat16_rn(static_cast<float>(x));
  }
};

template <>
struct HardwareCastImpl<Device::Type::kQy, half, int> {
  __host__ __device__ static half Apply(int x) { return __float2half_rn(static_cast<float>(x)); }
};

template <>
struct HardwareCastImpl<Device::Type::kQy, __nv_bfloat16, double> {
  __host__ __device__ static __nv_bfloat16 Apply(double x) {
    return __double2bfloat16(x);
  }
};

template <>
struct HardwareCastImpl<Device::Type::kQy, half, double> {
  __host__ __device__ static half Apply(double x) { return __double2half(x); }
};

template <>
struct HardwareCastImpl<Device::Type::kQy, half, __nv_bfloat16> {
  __host__ __device__ static half Apply(__nv_bfloat16 x) { return __half(x); }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_DEVICES_QY_CASTER_H_
