// GPU runtime calls of the drivers, for CUDA or HIP (compile with -DSMA_HIP for HIP).
// The drivers only need a few calls: buffers for the initial upload, synchronisation around timers,
// free/total device memory (peak memory sampler) and the device name. Errors are ignored, as before (the
// libraries report their own; a failed upload shows as a wrong residual).
#pragma once

#include <cstddef>
#include <string>

#if defined(SMA_HIP)
#include <hip/hip_runtime.h>
#define SMA_GPU(name) hip##name
using sma_gpu_props = hipDeviceProp_t;
#else
#include <cuda_runtime.h>
#define SMA_GPU(name) cuda##name
using sma_gpu_props = cudaDeviceProp;
#endif

namespace gpu {
template <class T>
inline void alloc(T** p, size_t bytes) { (void)SMA_GPU(Malloc)((void**)p, bytes); }
inline void release(void* p) { (void)SMA_GPU(Free)(p); }
inline void to_device(void* dst, const void* src, size_t bytes) {
  (void)SMA_GPU(Memcpy)(dst, src, bytes, SMA_GPU(MemcpyHostToDevice));
}
inline void to_host(void* dst, const void* src, size_t bytes) {
  (void)SMA_GPU(Memcpy)(dst, src, bytes, SMA_GPU(MemcpyDeviceToHost));
}
inline void zero(void* p, size_t bytes) { (void)SMA_GPU(Memset)(p, 0, bytes); }
inline void sync() { (void)SMA_GPU(DeviceSynchronize)(); }
inline void mem_info(size_t* free_b, size_t* total_b) { (void)SMA_GPU(MemGetInfo)(free_b, total_b); }
inline std::string device_name() {
  sma_gpu_props p;
  int dev = 0;
  (void)SMA_GPU(GetDevice)(&dev);
  (void)SMA_GPU(GetDeviceProperties)(&p, dev);
  return p.name;
}
}  // namespace gpu
