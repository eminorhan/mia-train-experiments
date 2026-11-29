#!/bin/bash
# make_data_configs.py on the code the fine-tunes will run: read-only copies of miao 0.5.0 and mia-train.
#   cd ~/projects/mia-train-experiments && bsub -P miaai -n 4 -W 1:00 \
#     -o /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_cellmap/jobs/make_data_configs_%J.log \
#     bash lmd_ssl_v3_cellmap/make_data_configs.sh
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX=/scratch/$USER/pyc_$LSB_JOBID
trap 'rm -rf "$PYTHONPYCACHEPREFIX"' EXIT
export MIAO_SRC=${MIAO_SRC:-/nrs/scicompsoft/orhane/probes/miao-pinned/c53052d/src}
export MIA_TRAIN=${MIA_TRAIN:-/nrs/scicompsoft/orhane/probes/mia-train-pinned/a1812c2}
export PYTHONPATH=$MIAO_SRC:$MIA_TRAIN/src
HERE="$(cd "$(dirname "$0")" && pwd)"
/groups/scicompsoft/home/orhane/myvenv/bin/python -u "$HERE/make_data_configs.py"
