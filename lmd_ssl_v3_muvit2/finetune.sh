#!/usr/bin/env bash
# lmd_ssl_v3_muvit2, step 2: fine-tune the pretrained encoder on the CellMap fit volumes (finetune.toml) on one
# B300 node, 8 GPUs. First put the pretraining run's directory into finetune.toml ([init] path).
# Submit from the repository's root:
#
#   bsub -P miaai -q gpu_b300 -gpu "num=8" -n 96 -W 24:00 -r -J lmd3mv2_finetune \
#        -o /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2/jobs/finetune_%J.log \
#        bash lmd_ssl_v3_muvit2/finetune.sh
#
# The run directory appears as runs/lmd3mv2__finetune_<date>_<time>/, with a checkpoint every 5k steps.
set -euxo pipefail
CONFIGS=/groups/scicompsoft/home/orhane/projects/mia-train-experiments/lmd_ssl_v3_muvit2
EXPERIMENT=${EXPERIMENT:-/nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2}
MIA_TRAIN=${MIA_TRAIN:-/nrs/scicompsoft/orhane/probes/mia-train-pinned/35f8e51}
MIAO_SRC=${MIAO_SRC:-/nrs/scicompsoft/orhane/probes/miao-pinned/c53052d/src}
VENV=/groups/scicompsoft/home/orhane/myvenv/bin

export PYTHONPATH=$MIA_TRAIN/src:$MIAO_SRC
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TORCHINDUCTOR_LAYOUT_OPTIMIZATION=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SCRATCH=/scratch/$USER/lmd3mv2_$LSB_JOBID
mkdir -p $SCRATCH
trap 'rm -rf $SCRATCH' EXIT TERM
export PYTHONPYCACHEPREFIX=$SCRATCH/pyc TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor

cd $MIA_TRAIN
$VENV/torchrun --standalone --nproc_per_node=8 src/train.py \
    --config $CONFIGS/finetune.toml \
    --output-root $EXPERIMENT/runs \
    --resume
