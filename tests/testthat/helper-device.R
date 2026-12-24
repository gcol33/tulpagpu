skip_if_no_cuda <- function(capability = "driver") {
  info <- gpu_info()
  if (!isTRUE(info$available)) testthat::skip(paste("CUDA unavailable:", info$reason))
  for (required in capability) {
    reason <- info$library_reasons[[required]]
    if (is.null(reason)) stop("unknown CUDA capability")
    if (nzchar(reason)) testthat::skip(paste("CUDA", required, "unavailable:", reason))
  }
  invisible(info)
}

# The root of an installed CUDA 12 toolkit: its Windows installer sets
# CUDA_PATH_V12_<minor>. NULL when there is none.
cuda12_root <- function() {
  env <- Sys.getenv()
  roots <- env[grepl("^CUDA_PATH_V12_[0-9]+$", names(env))]
  roots <- roots[nzchar(roots) & dir.exists(roots)]
  if (length(roots)) unname(roots[[length(roots)]]) else NULL
}

# Where tools/install-cudss.R unpacks cuDSS.
cudss_cache_root <- function() file.path(tools::R_user_dir("tulpaGPU", "cache"), "cudss")

has_cudss <- function(root) {
  length(list.files(file.path(root, "bin"), pattern = "^cudss64_[0-9]+[.]dll$")) > 0L
}

# The cuDSS root the device tests run with: CUDSS_DIR when it is set, else the
# cached copy, else none (the loader then finds cuDSS on the PATH or not at all).
cudss_test_root <- function(configured = Sys.getenv("CUDSS_DIR"), cached = cudss_cache_root()) {
  if (nzchar(configured)) configured else if (has_cudss(cached)) cached else ""
}

# Evaluate `code` (a character vector of R lines whose last value is returned)
# in a new R process that loads tulpaGPU as this one did. The runtime libraries
# are loaded once per process, so a different toolkit needs a process of its
# own: `cuda_path` becomes its CUDA_PATH, and the PATH entries holding a CUDA
# runtime library are dropped so that only that root is searched.
device_subprocess <- function(code, cuda_path) {
  source_path <- if (requireNamespace("pkgload", quietly = TRUE) &&
                     pkgload::is_dev_package("tulpaGPU")) getNamespaceInfo("tulpaGPU", "path") else ""
  script <- tempfile(fileext = ".R"); result <- tempfile(fileext = ".rds")
  on.exit(unlink(c(script, result)), add = TRUE)
  writeLines(c(
    sprintf(".libPaths(%s)", paste(deparse(.libPaths()), collapse = "")),
    if (nzchar(source_path)) sprintf("pkgload::load_all(%s, quiet = TRUE)", deparse(source_path))
    else "library(tulpaGPU)",
    "value <- local({", code, "})",
    sprintf("saveRDS(value, %s)", deparse(result))), script)
  runtime <- "^(cublas|cusolver|nvrtc)64_.*[.]dll$"
  path <- strsplit(Sys.getenv("PATH"), .Platform$path.sep, fixed = TRUE)[[1L]]
  path <- path[!vapply(path, function(dir) length(list.files(dir, pattern = runtime)) > 0L, TRUE)]
  output <- withr::with_envvar(
    c(PATH = paste(path, collapse = .Platform$path.sep), CUDA_PATH = cuda_path),
    system2(file.path(R.home("bin"), "Rscript"), c("--vanilla", shQuote(script)),
            stdout = TRUE, stderr = TRUE))
  if (!file.exists(result)) stop(paste(c("the device subprocess failed:", output), collapse = "\n"))
  readRDS(result)
}

skip_if_not_slow <- function() {
  if (!identical(tolower(Sys.getenv("TULPA_SLOW_TESTS")), "true")) {
    testthat::skip("full-validation tier: set TULPA_SLOW_TESTS=true to run the large device fits")
  }
}

device_nngp_fixture <- function(batch, nn) {
  n <- as.integer(batch + 1L)
  i <- seq_len(n)
  coords <- cbind(i * 0.02, sin(i * 0.73) * 0.1)
  idx <- matrix(0L, n, nn)
  distances <- matrix(0, n, nn)
  for (k in seq_len(nn)) {
    rows <- seq.int(k + 1L, n)
    idx[rows, k] <- rows - k
    distances[rows, k] <- sqrt(rowSums((coords[rows, , drop = FALSE] -
                                       coords[rows - k, , drop = FALSE])^2))
  }
  list(w = sin(i * 0.33), coords = coords, nn_idx = idx, nn_dist = distances,
       nn_order = seq.int(0L, n - 1L), sigma2 = 0.9, phi = 0.4, cov_type = 0L)
}

smc_nngp_fixture <- function(name) {
  cfg <- switch(name,
    F1 = c(J = 12, n = 72, s2 = 0.5, range = 0.3, noise = 0.25, seed = 20))
  set.seed(cfg[["seed"]])
  J <- as.integer(cfg[["J"]]); n <- as.integer(cfg[["n"]])
  xy <- data.frame(lon = runif(J), lat = runif(J))
  loc <- rep_len(1:J, n); x <- rnorm(n)
  d <- data.frame(lon = xy$lon[loc], lat = xy$lat[loc], x = x)
  sp <- tulpa:::.gp_sampler_spec(tulpa:::validate_gp(
    tulpa::spatial_gp(~lon + lat, nn = J - 1L), d))
  D <- as.matrix(dist(sp$coords))
  A <- outer(sp$obs_to_loc + 1L, 1:J, "==") * 1
  w <- t(chol(cfg[["s2"]] * exp(-D / cfg[["range"]]) + diag(1e-8, J))) %*% rnorm(J)
  y <- 1 + 0.5 * x + as.numeric(A %*% w) + rnorm(n, 0, sqrt(cfg[["noise"]]))
  stopifnot(length(y) == n, nrow(sp$coords) == J, ncol(A) == J)
  list(y = y, X = cbind(1, x), A = A, D = D, sp = sp, noise = cfg[["noise"]])
}

expect_device_equal <- function(actual, expected, tolerance, quantity) {
  testthat::expect_identical(length(actual), length(expected), info = quantity)
  testthat::expect_identical(dim(actual), dim(expected), info = quantity)
  if (length(actual) != length(expected) || !identical(dim(actual), dim(expected)))
    return(invisible(NULL))
  values <- as.numeric(actual); reference <- as.numeric(expected)
  finite <- is.finite(reference)
  testthat::expect_identical(is.finite(values), finite, info = quantity)
  if (!identical(is.finite(values), finite)) return(invisible(NULL))
  testthat::expect_identical(values[!finite], reference[!finite], info = quantity)
  scale <- max(abs(reference[finite]), 1)
  error <- max(c(0, abs(values[finite] - reference[finite])))
  output <- Sys.getenv("TULPA_DEVICE_EQUIVALENCE", "")
  if (nzchar(output)) {
    row <- data.frame(quantity = quantity, scale = scale,
      absolute_error = error, relative_tolerance = tolerance)
    utils::write.table(row, output, sep = ",", append = file.exists(output),
      row.names = FALSE, col.names = !file.exists(output), quote = TRUE)
  }
  testthat::expect_true(error <= tolerance * scale,
    info = sprintf("%s: reference scale %.17g, relative tolerance %.3g",
                   quantity, scale, tolerance))
}
