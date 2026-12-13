#!/usr/bin/env bash
# lmd_ssl_v3_muvit2, step 4: score one checkpoint's predictions with mia-evals (mean IoU over 48 classes on the
# 45 test crops). A CPU job. Submit from the repository's root, with predict.sh's two arguments:
#
#   bsub -P miaai -n 8 -W 1:00 -J lmd3mv2_score \
#        -o /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2/jobs/score_%J.log \
#        bash lmd_ssl_v3_muvit2/score.sh \
#        /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2/runs/lmd3mv2__finetune_<date>_<time> 25000
#
# The record goes to this experiment's own board, eval/board/, not to mia-evals' leaderboard. To publish a row on
# the leaderboard, score without --leaderboard, --no-scored and --scratch (see lmd_ssl_v3_cellmap/score.sh).
set -euxo pipefail
RUN=$1
STEP=$2
EXPERIMENT=${EXPERIMENT:-/nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2}
MIA_EVALS=/groups/scicompsoft/home/orhane/projects/mia-evals
VENV=/groups/scicompsoft/home/orhane/myvenv/bin
PREDICTIONS=$EXPERIMENT/eval/$(basename $RUN)/step$STEP/test
RECORD=$(basename $RUN).step$STEP.identity

export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPYCACHEPREFIX=/scratch/$USER/lmd3mv2_$LSB_JOBID/pyc
trap 'rm -rf /scratch/$USER/lmd3mv2_$LSB_JOBID' EXIT TERM

cd $MIA_EVALS
# identity.toml: the predictions already are class ids, so nothing is fitted or post-processed.
$VENV/mia-evals score configs/cellmap_organelle_semantic_v2/identity.toml \
    --test $PREDICTIONS \
    --run-dir $RUN \
    --leaderboard $EXPERIMENT/eval/board --no-scored \
    --scratch $EXPERIMENT/eval/scratch/$RECORD
# Draw the board's tables again with the new record.
$VENV/mia-evals leaderboard --leaderboard $EXPERIMENT/eval/board
