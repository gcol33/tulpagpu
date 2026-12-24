# tulpaGPU 0.1.0

* First release. The CUDA routes of tulpa 0.8.0 (dense and sparse Cholesky
  factorizations, batched Laplace factorizations, basis products, observation
  scatter and fused likelihood kernels), the runtime-loaded CUDA layer, the
  calibrated crossover table and `gpu_info()` move here from tulpa. The package
  registers a backend through tulpa's `device_backend.h` interface when it loads.

* The runtime layer loads cuSOLVER, cuBLAS and NVRTC from a CUDA 13 or a
  CUDA 12 toolkit, all three from the same one, and `gpu_info()$libraries`
  names the files in use. `CUDA_PATH` and `CUDSS_DIR` may be written with
  forward slashes.
