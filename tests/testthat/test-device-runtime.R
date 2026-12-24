test_that("gpu_info describes one usable context or a concrete reason", {
  info <- gpu_info()
  expect_s3_class(info, "tulpa_gpu_info")
  expect_identical(info$initializations, 1L)
  expect_named(info$libraries, c("driver", "cusolver", "cublas", "nvrtc", "cudss"))
  if (info$available) {
    expect_gt(info$device_count, 0L)
    expect_true(nzchar(info$name))
    expect_identical(info$reason, "")
  } else {
    expect_identical(info$device_count, 0L)
    expect_true(nzchar(info$reason))
    expect_output(print(info), "CUDA unavailable")
  }
})


test_that("the sparse tests take CUDSS_DIR first and the cached cuDSS second", {
  cached <- withr::local_tempdir()
  expect_identical(cudss_test_root("", cached), "")
  dir.create(file.path(cached, "bin"))
  expect_identical(cudss_test_root("", cached), "")
  file.create(file.path(cached, "bin", "cudss64_1.dll"))
  expect_identical(cudss_test_root("", cached), cached)
  expect_identical(cudss_test_root("D:/cudss", cached), "D:/cudss")
})

skip_on_cran()

test_that("concurrent initialization calls share one context", {
  skip_on_cran()
  skip_if_no_cuda()
  expect_identical(cpp_gpu_test("init", numeric(), threads = 16L)$initializations, 1L)
})

test_that("RAII buffers preserve values and reject an oversized copy", {
  skip_on_cran()
  skip_if_no_cuda()
  x <- seq(-2, 2, length.out = 257)
  expect_identical(cpp_gpu_test("buffer", x)$output, x)
  expect_identical(cpp_gpu_test("buffer", numeric())$output, numeric())
  expect_error(cpp_gpu_test("bounds", x), "copy exceeds allocation")
  expect_identical(cpp_gpu_test("buffer", x)$output, x)
})

test_that("NVRTC compiles shipped source and launches a driver kernel", {
  skip_on_cran()
  skip_if_no_cuda("nvrtc")
  x <- seq(-5, 5, length.out = 513)
  y <- cos(x)
  result <- tulpa:::cpp_device_axpy(x, y, 0.13, "cuda")
  expect_true(result$used_cuda)
  expect_device_equal(result$value, y + 0.13 * x, 1e-14, "axpy")
  expect_error(cpp_gpu_test("compile", numeric(), "invalid CUDA source"),
               "NVRTC::nvrtcCompileProgram failed")
  expect_device_equal(tulpa:::cpp_device_axpy(x, y, 0.13, "cuda")$value,
                      y + 0.13 * x, 1e-14, "axpy after failed compile")
})

test_that("a CUDA 12 toolkit serves the solver, BLAS and compiler routes", {
  skip_on_cran()
  skip_on_os(c("linux", "mac", "solaris"))
  skip_if_no_cuda()
  root <- cuda12_root()
  skip_if(is.null(root), "no CUDA 12 toolkit is installed (CUDA_PATH_V12_<minor> is unset)")
  run <- device_subprocess(c(
    "n <- 33L",
    "a <- outer(seq_len(n), seq_len(n), function(i, j) exp(-abs(i - j) / 4)) + diag(0.1, n)",
    "rhs <- cbind(sin(seq_len(n)), cos(seq_len(n)))",
    "y <- sin(seq_len(4099L) * 0.01)",
    "list(info = unclass(gpu_info()),",
    "     dense = lapply(c(cpu = 'cpu', cuda = 'cuda'), function(choice)",
    "       tulpa:::cpp_device_dense(a, rhs, 'dense_gp', choice)),",
    "     likelihood = tulpaGPU:::cpp_gpu_likelihood_sequence(y, 2L, 2L)[[1L]], y = y)"), root)
  expect_true(run$info$available)
  loaded <- basename(run$info$libraries[c("cusolver", "cublas", "nvrtc")])
  expect_identical(unname(loaded), c("cusolver64_11.dll", "cublas64_12.dll", "nvrtc64_120_0.dll"))
  expect_identical(unname(run$info$library_reasons[c("cusolver", "cublas", "nvrtc")]), rep("", 3L))
  expect_true(run$dense$cuda$used_cuda)
  for (quantity in c("lower", "solution", "logdet"))
    expect_device_equal(run$dense$cuda[[quantity]], run$dense$cpu[[quantity]], 1e-9,
                        paste("CUDA 12 dense", quantity))
  expect_identical(run$likelihood$error, "")
  intercept <- outer(seq_len(2L), seq_len(2L)) * 0.1
  expect_device_equal(run$likelihood$value,
    apply(intercept, 2L, function(a) sum(-0.5 * outer(run$y, a, "-")^2)), 1e-10,
    "CUDA 12 likelihood value")
  expect_device_equal(run$likelihood$gradient,
    as.numeric(apply(intercept, 2L, function(a) colSums(outer(run$y, a, "-")))), 1e-10,
    "CUDA 12 likelihood gradient")
})
