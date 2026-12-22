#!/bin/bash
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
here=$(cd "$(dirname "$0")" && pwd)
exec "${DAW_NNSVS_ENV:-${VIRTUAL_ENV:?Activate a Python environment or set DAW_NNSVS_ENV}}/bin/python" "$here/src/training_worker.py" "$@"
