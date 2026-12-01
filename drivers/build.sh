#!/bin/bash
# Build the three bench drivers against the spack environment.
# Usage: drivers/build.sh [hypre|petsc|muelu ...]   (default: all). Install dir: $SMA_WORK/bin
set -u
: ${SMA_GPU_BACKEND:?source machines/<machine>/env.sh (SMA_GPU_BACKEND=cuda|hip)}
here=$(cd $(dirname $0) && pwd)
spack env activate $SMA_WORK/env || exit 1
libs=${*:-hypre petsc muelu}
rc=0
for lib in $libs; do
  bdir=$SMA_WORK/build/driver-$lib
  extra=""
  case $lib in
    hypre) pfx="$(spack location -i hypre)" ;;
    petsc) pfx="$(spack location -i petsc)"; export PKG_CONFIG_PATH=$pfx/lib/pkgconfig:${PKG_CONFIG_PATH:-} ;;
    muelu) pfx="$(spack location -i trilinos)"
           # the C++ compiler Kokkos was built with
           case $SMA_GPU_BACKEND in
             cuda) extra="-DCMAKE_CXX_COMPILER=$(spack location -i kokkos-nvcc-wrapper)/bin/nvcc_wrapper" ;;
             hip)  extra="-DCMAKE_CXX_COMPILER=$(spack location -i hip)/bin/hipcc" ;;
           esac ;;
  esac
  [ $SMA_GPU_BACKEND = hip ] && pfx="$pfx;$(spack location -i hip)"   # hip-config.cmake
  echo "=== $lib (prefix $pfx)"
  rm -rf $bdir   # always configure from scratch: library prefixes change when the env is rebuilt
  cmake -S $here/$lib -B $bdir -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$pfx" -DSMA_GPU_BACKEND=$SMA_GPU_BACKEND \
        -DCMAKE_INSTALL_PREFIX=$SMA_WORK -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON $extra || { rc=1; continue; }
  cmake --build $bdir -j 16 && cmake --install $bdir || rc=1
done
exit $rc
