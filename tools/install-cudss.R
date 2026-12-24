# Unpacks NVIDIA's cuDSS archive for Windows into the root the device tests and
# the release gate read when CUDSS_DIR is unset (cudss_cache_root()). Run from
# the package root:
#   Rscript tools/install-cudss.R [--cuda 13|12] [--archive <downloaded zip>]
# --cuda is the major version of the CUDA toolkit in use, by default that of
# CUDA_PATH. The environment of the user is not changed.
source('tests/testthat/helper-device.R')
args <- commandArgs(trailingOnly = TRUE)
option <- function(name, default = NULL) {
  at <- match(paste0('--', name), args)
  if (is.na(at)) return(default)
  if (at == length(args)) stop('missing value for --', name)
  args[[at + 1L]]
}
if (.Platform$OS.type != 'windows') stop('on Linux, install cuDSS where the dynamic loader finds libcudss.so.1')

version <- '1.0.0.35'
# From https://developer.download.nvidia.com/compute/cudss/redist/redistrib_1.0.0.json
sha256 <- c('12' = '7d3f5c0bbd80a2b425d5780fadd6002f9fa4207e99829565f458b90b897b01a6',
            '13' = 'be24e7cde2e061dd66fedddac244775b21d0739845b1b39135133bd519e9040f')
toolkit <- sub('^v([0-9]+).*', '\\1', basename(normalizePath(Sys.getenv('CUDA_PATH', '.'), '/', FALSE)))
cuda <- option('cuda', toolkit)
if (!cuda %in% names(sha256)) stop('pass --cuda 12 or --cuda 13, the major version of the CUDA toolkit')

name <- sprintf('libcudss-windows-x86_64-%s_cuda%s-archive', version, cuda)
root <- cudss_cache_root()
dir.create(dirname(root), recursive = TRUE, showWarnings = FALSE)
# Beside the root, so that the final rename stays on one volume.
work <- tempfile('cudss-', dirname(root))
dir.create(work)
status <- tryCatch({
  archive <- option('archive')
  if (is.null(archive)) {
    archive <- file.path(work, paste0(name, '.zip'))
    options(timeout = max(3600, getOption('timeout')))
    utils::download.file(paste0('https://developer.download.nvidia.com/compute/cudss/redist/',
      'libcudss/windows-x86_64/', basename(archive)), archive, mode = 'wb')
  }
  if (!identical(unname(tools::sha256sum(archive)), sha256[[cuda]]))
    stop('the checksum of ', archive, ' differs from the published one')
  utils::unzip(archive, exdir = work)
  if (!has_cudss(file.path(work, name))) stop('the archive holds no cuDSS library')
  unlink(root, recursive = TRUE)
  if (dir.exists(root)) stop('cannot replace ', root, ': is a process using it?')
  if (!file.rename(file.path(work, name), root)) stop('cannot move the library to ', root)
  cat('cuDSS ', version, ' for CUDA ', cuda, ' is in ', root, '\n', sep = '')
  0L
}, error = function(e) { message(conditionMessage(e)); 1L })
unlink(work, recursive = TRUE)
quit(status = status)
