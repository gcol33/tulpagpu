# The runtime libraries are looked up once per process, at the first device
# operation, so the root is set before any test runs.
withr::local_envvar(CUDSS_DIR = cudss_test_root(), .local_envir = testthat::teardown_env())
