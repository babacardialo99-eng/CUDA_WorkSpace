# CUDA Workspace

My CUDA learning workspace: GPU kernels, optimizations, and benchmarks.

| # | Project | Topic | Status |
|---|---------|-------|--------|
| 01 | [Tiled matrix multiplication](01_tiled_matmul/) | naive vs shared-memory tiling vs cuBLAS | in progress |

## Build any project
    nvcc -O3 -arch=native -o program file.cu -lcublas
