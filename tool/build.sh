#!/usr/bin/env bash
# Build HashWeaveGPU. Outputs next to this script:
#   kgraph      CUDA + thrust + OpenMP binary (needs nvcc)
#   kgraph_cpu  CPU-only fallback of the same algorithm (used by run.sh only if the GPU binary is
#               missing or fails, e.g. no usable CUDA device)
set -uo pipefail
cd "$(dirname "$0")"
rm -f kgraph kgraph_cpu build.log
if command -v nvcc >/dev/null 2>&1; then
  FLAGS="-O3 -std=c++17 -Xcompiler -fopenmp -Xcompiler -O3 -Wno-deprecated-gpu-targets"
  # preferred: libstdc++/libgcc linked statically (fewer runtime library dependencies)
  nvcc $FLAGS -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc -o kgraph kgraph.cu -lgomp >> build.log 2>&1
  if [ ! -x kgraph ] || ! ./kgraph --selftest >/dev/null 2>&1; then
    echo "static-libstdc++ GPU build failed or not runnable, retrying with default linking" >&2
    rm -f kgraph
    nvcc $FLAGS -o kgraph kgraph.cu -lgomp >> build.log 2>&1 || echo "GPU build failed (see build.log)" >&2
  fi
else
  echo "nvcc not found: building the CPU fallback only" >&2
fi
g++ -O3 -std=c++17 -fopenmp -DCPU_ONLY -x c++ kgraph.cu -o kgraph_cpu >> build.log 2>&1 || echo "CPU fallback build failed (see build.log)" >&2
if [ -x kgraph ]; then echo "built $(pwd)/kgraph"; fi
if [ -x kgraph_cpu ]; then echo "built $(pwd)/kgraph_cpu"; fi
if [ ! -x kgraph ] && [ ! -x kgraph_cpu ]; then cat build.log >&2; exit 1; fi
exit 0
