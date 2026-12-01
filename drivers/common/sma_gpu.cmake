# GPU runtime of the drivers: -DSMA_GPU_BACKEND=cuda|hip (drivers/build.sh passes $SMA_GPU_BACKEND).
# Defines SMA_GPU_LIBS (to link), SMA_GPU_DRIVER_LIBS (the CUDA driver library, for drivers linking Kokkos)
# and SMA_GPU_DEFS (compile definitions, SMA_HIP for sma_gpu.hpp).
set(SMA_GPU_BACKEND "" CACHE STRING "GPU runtime: cuda or hip")
if(SMA_GPU_BACKEND STREQUAL "cuda")
  find_package(CUDAToolkit REQUIRED)
  set(SMA_GPU_LIBS CUDA::cudart)
  # on GPU-less build nodes CMake resolves libcuda to the CUDA stub library
  set(SMA_GPU_DRIVER_LIBS CUDA::cuda_driver)
  set(SMA_GPU_DEFS "")
elseif(SMA_GPU_BACKEND STREQUAL "hip")
  find_package(hip REQUIRED)
  set(SMA_GPU_LIBS hip::host)
  set(SMA_GPU_DRIVER_LIBS "")
  set(SMA_GPU_DEFS SMA_HIP)
else()
  message(FATAL_ERROR "SMA_GPU_BACKEND must be cuda or hip (got '${SMA_GPU_BACKEND}')")
endif()
