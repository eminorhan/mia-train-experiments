#!/bin/bash
# Write the data configs (make_data_configs.py) with the code the runs use: read-only copies of miao 0.5.0 and
# of mia-train. From the repository's root:
#   bsub -P miaai -n 4 -W 1:00 -R "select[hname!=h06u02]" \
#     -o /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2/jobs/make_data_configs_%J.log \
#     bash lmd_ssl_v3_muvit2/make_data_configs.sh
# (h06u02 is left out: jobs that open many stores have hung there twice.)
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX=/scratch/$USER/pyc_$LSB_JOBID
trap 'rm -rf "$PYTHONPYCACHEPREFIX"' EXIT
export MIAO_SRC=${MIAO_SRC:-/nrs/scicompsoft/orhane/probes/miao-pinned/c53052d/src}
export MIA_TRAIN=${MIA_TRAIN:-/nrs/scicompsoft/orhane/probes/mia-train-pinned/35f8e51}
export PYTHONPATH=$MIAO_SRC:$MIA_TRAIN/src
HERE="$(cd "$(dirname "$0")" && pwd)"
/groups/scicompsoft/home/orhane/myvenv/bin/python -u "$HERE/make_data_configs.py" "$@"
