#!/bin/bash
# make_data_configs.py on the code the fine-tunes will run: read-only copies of miao 0.5.0 and mia-train.
#   cd ~/projects/mia-train-experiments && bsub -P miaai -n 4 -W 1:00 \
#     -o /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_cellmap/jobs/make_data_configs_%J.log \
#     bash lmd_ssl_v3_cellmap/make_data_configs.sh [task] [--no-window]
# task: cellmap_organelle_semantic_v2 (the default), cellmap_organelle_semantic_v1 (the `_task_v1` files) or
# cellmap_organelle_semantic_fewshot_v1 (`_task_fewshot_v1`). --no-window (`_nowindow` files): no window on 8-bit stores.
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX=/scratch/$USER/pyc_$LSB_JOBID
trap 'rm -rf "$PYTHONPYCACHEPREFIX"' EXIT
export MIAO_SRC=${MIAO_SRC:-/nrs/scicompsoft/orhane/probes/miao-pinned/c53052d/src}
export MIA_TRAIN=${MIA_TRAIN:-/nrs/scicompsoft/orhane/probes/mia-train-pinned/a1812c2}
export PYTHONPATH=$MIAO_SRC:$MIA_TRAIN/src
HERE="$(cd "$(dirname "$0")" && pwd)"
/groups/scicompsoft/home/orhane/myvenv/bin/python -u "$HERE/make_data_configs.py" "$@"
