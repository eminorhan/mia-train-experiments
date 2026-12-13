#!/usr/bin/env bash
# lmd_ssl_v3_muvit2, step 3: predict the 45 test crops of cellmap_organelle_semantic_v2 with one checkpoint of
# the fine-tuning run, on one GPU. Submit from the repository's root, naming the run directory and the step:
#
#   bsub -P miaai -q gpu_h200 -gpu "num=1" -n 4 -W 4:00 -J lmd3mv2_predict \
#        -o /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2/jobs/predict_%J.log \
#        bash lmd_ssl_v3_muvit2/predict.sh \
#        /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2/runs/lmd3mv2__finetune_<date>_<time> 25000
#
# Writes one artifact per crop, <crop>.zarr (uint8 CellMap ids at the crop's own voxel size), into
#   eval/<run directory's name>/step<step>/test/
set -euxo pipefail
RUN=$1
STEP=$2
CONFIGS=/groups/scicompsoft/home/orhane/projects/mia-train-experiments/lmd_ssl_v3_muvit2
EXPERIMENT=${EXPERIMENT:-/nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2}
MIA_TRAIN=${MIA_TRAIN:-/nrs/scicompsoft/orhane/probes/mia-train-pinned/35f8e51}
MIAO_SRC=${MIAO_SRC:-/nrs/scicompsoft/orhane/probes/miao-pinned/c53052d/src}
VENV=/groups/scicompsoft/home/orhane/myvenv/bin
OUT=$EXPERIMENT/eval/$(basename $RUN)/step$STEP/test

export PYTHONPATH=$MIA_TRAIN/src:$MIAO_SRC
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SCRATCH=/scratch/$USER/lmd3mv2_$LSB_JOBID
mkdir -p $SCRATCH $OUT
trap 'rm -rf $SCRATCH' EXIT TERM
export PYTHONPYCACHEPREFIX=$SCRATCH/pyc TMPDIR=$SCRATCH

cd $MIA_TRAIN
# --argmax: write class ids, not scores.  --no-truth: the scorer reads the labels from the stores.
# --cover-box: tile each crop's box up to its faces.
$VENV/python src/predict.py $RUN --step $STEP \
    --data-config $CONFIGS/data_configs/cellmap_test_native_p64.yaml \
    --out $OUT --argmax --no-truth --cover-box
