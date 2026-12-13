#!/usr/bin/env bash
# Predict and score lmd_ssl_v3_cellmap arms on the mia-evals task each was fine-tuned on: one prediction job per
# checkpoint, covering every test crop (the checkpoint loads once), then a CPU scoring job chained on it. The route
# is identity: predict.py --argmax writes uint8 CellMap ids, which mia-evals scores as written. Nothing is fitted,
# so the fit split is not predicted. lmd_ssl_v2_cellmap/score.sh on the code these runs train with.
#
#   bash lmd_ssl_v3_cellmap/score.sh 1a_base_250k                       # its final checkpoint
#   bash lmd_ssl_v3_cellmap/score.sh 1a_base_250k --steps 25000,20000,15000,10000,5000
#   bash lmd_ssl_v3_cellmap/score.sh 1a_base_250k --steps 25000 --after <job>   # for a run that has not ended yet
#   bash lmd_ssl_v3_cellmap/score.sh ... --predict-only | --score-only | --dry-run
#   PREDICT_QUEUE=gpu_b300 PREDICT_WALL=12:00 bash lmd_ssl_v3_cellmap/score.sh ...
#   PREDICT_PARTS=12 bash lmd_ssl_v3_cellmap/score.sh ...        # 12 prediction jobs per checkpoint (see below)
#   PREDICT_SLOTS=12 bash lmd_ssl_v3_cellmap/score.sh ...        # slots per prediction job; default 4 (160 GiB)
#   PREDICT_BIG_PARTS="5 6" bash lmd_ssl_v3_cellmap/score.sh ... # those parts: 24 slots on 2 GPUs (960 GiB)
#   SCORE_QUEUE=local bash lmd_ssl_v3_cellmap/score.sh ...       # the scorers' queue; default: LSF's choice (short)
#   SCORE_AFTER="<job> ..." bash lmd_ssl_v3_cellmap/score.sh ... --score-only   # the scorer also waits for these jobs
#   BOARD=$EXP/eval/board bash lmd_ssl_v3_cellmap/score.sh ...   # records into that board, not mia-evals' leaderboard
#   BOARD=$EXP/eval/board bash lmd_ssl_v3_cellmap/score.sh 1a_base_250k --steps 25000 --score-only \
#     --task cellmap_organelle_semantic_v1                       # its predictions scored on another task's test crops
#
# The arm's training data config picks the task and the prediction boxes:
#   data_configs/train_native[_nowindow].yaml       cellmap_organelle_semantic_v2, predict_native[_nowindow].yaml
#   data_configs/train_native_p384.yaml     the same task with 384^3 windows, predict_native_p384.yaml
#   data_configs/train_native_labelgrid.yaml   the same task on each crop's label grid, predict_native_labelgrid.yaml
#   data_configs/train_native_p384_labelgrid.yaml   both: 384^3 windows on the label grid, predict_native_p384_labelgrid.yaml
#   data_configs/train_native_task_v1.yaml  cellmap_organelle_semantic_v1, data_configs/predict_native_task_v1.yaml
#   data_configs/train_native_task_fewshot_v1[_nowindow].yaml
#                                           cellmap_organelle_semantic_fewshot_v1, predict_native_<the same ending>
#
# PREDICT_PARTS=<n> predicts each checkpoint with n jobs instead of one, for a task with many test crops (the
# few-shot task has 193, 6,936 tiles). Each job takes its share of the crops, balanced by tiles (predict_part.py),
# and writes into the checkpoint's one folder; the scorer waits for all of them.
#
# --task <task> scores the run's predictions against another task instead, one whose test crops are all among the
# predicted ones (version 1's 43 test crops are among version 2's 45, with the same prediction boxes). Such a row
# says how a run fine-tuned on one fit split does on the other task's test crops. It is not an entry of that task,
# whose rows are fine-tuned on its own fit split, so it needs BOARD, and --score-only: nothing new is predicted.
#
# With BOARD set, the records and the task's table go to that leaderboard root instead (mia-evals' --leaderboard), no
# scored copies are kept (they only feed the views, whose keys stay with mia-evals' leaderboard) and scratch goes under
# $EXP/eval/scratch/; render the board once after the last scorer: mia-evals leaderboard --leaderboard $BOARD.
# To publish such rows later, score them again without BOARD (--score-only): the predictions are kept.
#
# Every listed checkpoint is scored on the test crops, each its own record <run>.step<N>.identity: the fit split is
# these models' own training crops, so it cannot choose a checkpoint.
#
#   predictions   $EXP/eval/<arm>/step<N>/test/<volume>.zarr, and .done once predict.py has written them all
#   scored labellings and scratch   /nrs/scicompsoft/orhane/mia-evals/<task>/{scored,scorescratch}/<record>
#   job scripts   $EXP/jobs/eval/<time>_<arm>/, their logs beside them
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
# Prediction runs the code the runs train with (submit.sh), as read-only copies: mia-train a1812c2 and
# miao 0.5.0 (c53052d). Scoring uses the mia-evals checkout.
MIA_TRAIN=${MIA_TRAIN:-/nrs/scicompsoft/orhane/probes/mia-train-pinned/a1812c2}
MIAO_SRC=${MIAO_SRC:-/nrs/scicompsoft/orhane/probes/miao-pinned/c53052d/src}
EVALS=/groups/scicompsoft/home/orhane/projects/mia-evals
VENV=/groups/scicompsoft/home/orhane/myvenv
PROJECT=miaai
EXP=/nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_cellmap
PREDICT_QUEUE=${PREDICT_QUEUE:-gpu_h200}
PARTS=${PREDICT_PARTS:-1}       # prediction jobs per checkpoint, each with its share of the crops
# Slots per prediction job (40 GiB each on the A100, H100, H200 and B300 queues). A job uses one core and peaks at
# 141 GiB on these three tasks (the 75-class scores of a 768^3 crop), so 4 is the floor: 2 would be killed for
# memory. Raise it for a queue with less memory per slot or a task with larger crops.
PREDICT_SLOTS=${PREDICT_SLOTS:-4}
# Parts whose crops need more host memory than that: they get PREDICT_BIG_SLOTS slots on PREDICT_BIG_GPUS GPUs
# (a queue allows 12 slots per GPU, so more than 480 GiB takes a second GPU, which stays idle).
PREDICT_BIG_PARTS=${PREDICT_BIG_PARTS:-}
PREDICT_BIG_SLOTS=${PREDICT_BIG_SLOTS:-24}
PREDICT_BIG_GPUS=${PREDICT_BIG_GPUS:-2}
SCORE_QUEUE=${SCORE_QUEUE:-}    # empty = LSF picks (short). `local` when short dispatches nothing behind a backlog.
SCORE_AFTER=${SCORE_AFTER:-}
BOARD=${BOARD:-}                # a leaderboard root of its own; empty = mia-evals' leaderboard

DRY=0 PREDICT=1 SCORE=1 STEPS="" AFTER="" ON=""
ARGS=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --dry-run) DRY=1 ;;
    --after) AFTER=$2; shift ;;
    --predict-only) SCORE=0 ;;
    --score-only) PREDICT=0 ;;
    --steps) STEPS=${2//,/ }; shift ;;
    --task) ON=$2; shift ;;
    -*) echo "unknown flag $1" >&2; exit 2 ;;
    *) ARGS+=("$1") ;;
  esac
  shift
done
STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)}   # names the folder of this call's job scripts

submit () {      # submit <name> <script> <bsub args...>   -> job id, or DRYRUN
  local name=$1 script=$2; shift 2
  if [[ $DRY -eq 1 ]]; then echo "    bsub -P $PROJECT $* -J $name bash $script" >&2; echo DRYRUN; return; fi
  bsub -P "$PROJECT" "$@" -J "$name" -o "${script%.sh}_%J.log" -e "${script%.sh}_%J.err" bash "$script" \
    | grep -o 'Job <[0-9]*>' | tr -dc 0-9
}

ARM=${ARGS[0]:?usage: score.sh <arm> [--steps N,N,..] [--after <job>] [--predict-only|--score-only] [--task <task>] [--dry-run]}
PATTERN=$EXP/runs/lmd3cm__${ARM}_20   # + the rest of its start stamp: the run's directory
run=$(ls -dt "$PATTERN"*/ 2>/dev/null | head -1 || true); run=${run%/}
if [[ -n "$run" ]]; then
  cfg=$run/config.toml
else
  # A run that has not started yet (--after): its directory is looked up when the jobs run, and its settings come
  # from the experiment's own config, which train.py copies into the run.
  [[ -n "$AFTER" ]] || { echo "no run directory ${PATTERN}* (--after <job> for a run not started yet)" >&2; exit 1; }
  [[ -n "$STEPS" ]] || { echo "a run not started yet has no checkpoints to default to: pass --steps" >&2; exit 2; }
  cfg=$HERE/$ARM.toml
fi
TRAIN=$(grep -o 'train_native[a-z0-9_]*\.yaml' "$cfg" | head -1 || true)
case $TRAIN in
  train_native.yaml | train_native_nowindow.yaml | train_native_p384.yaml | train_native_labelgrid.yaml \
    | train_native_p384_labelgrid.yaml)
    TASK=cellmap_organelle_semantic_v2 ;;
  train_native_task_v1.yaml) TASK=cellmap_organelle_semantic_v1 ;;
  train_native_task_fewshot_v1.yaml | train_native_task_fewshot_v1_nowindow.yaml)
    TASK=cellmap_organelle_semantic_fewshot_v1 ;;
  *) echo "$cfg names no training data config of this experiment" >&2; exit 1 ;;
esac
DATA=$HERE/data_configs/predict_${TRAIN#train_}
[[ -f $DATA ]] || { echo "no prediction config $DATA" >&2; exit 1; }
OWN=$TASK TAG=""                # the run's own task; TAG marks the job names and folders of a --task call
if [[ -n "$ON" && "$ON" != "$OWN" ]]; then
  [[ -n "$BOARD" && $PREDICT -eq 0 ]] || { echo "--task $ON (the run's own task is $OWN) needs BOARD and --score-only" >&2; exit 2; }
  other=$EVALS/configs/$ON/data/test.yaml
  [[ -f $other ]] || { echo "no task $ON in $EVALS/configs" >&2; exit 1; }
  missing=$(comm -23 <(sed -n 's/^- name: //p' "$other" | sort) <(sed -n 's/^- name: //p' "$DATA" | sort) | tr '\n' ' ')
  [[ -z "$missing" ]] || { echo "$(basename "$DATA") does not predict these test crops of $ON: $missing" >&2; exit 1; }
  TASK=$ON TAG=_on_${ON##*_}
fi
[[ -n "$STEPS" ]] || STEPS=$(ls -d "$run"/checkpoints/step_* | sed 's|.*step_||' | sort -n | tail -1)
for step in $STEPS; do
  [[ -d "$run/checkpoints/step_$step" || -n "$AFTER" ]] || { echo "no checkpoint step_$step in $run" >&2; exit 1; }
done
# The time goes to blending on the host, not to the GPU: 18.2 to 19.1 s per tile on an H200 node (2026-12-01),
# so 8.2 to 8.9 h for the 1,613 and 1,704 tiles of versions 1 and 2, and 36 h for the few-shot task's 6,936.
# PREDICT_PARTS divides that among jobs.
WALL=${PREDICT_WALL:-24:00}
RUN_NAME=$(basename "${run:-${PATTERN}<stamp>}")
TASK_DIR=/nrs/scicompsoft/orhane/mia-evals/$TASK
JOBS=$EXP/jobs/eval/${STAMP}_$ARM$TAG
[[ $DRY -eq 1 ]] && JOBS=$(mktemp -d)
mkdir -p "$JOBS"
if [[ $DRY -eq 0 && -n "$BOARD" ]]; then mkdir -p "$BOARD" "$EXP/eval/scratch"
elif [[ $DRY -eq 0 ]]; then mkdir -p "$TASK_DIR/scored" "$TASK_DIR/scorescratch"; fi
echo "run ${run:-${PATTERN}* once it starts} on $OWN ($(basename "$DATA"))${TAG:+, scored on the test crops of $TASK}, steps $STEPS"

for step in $STEPS; do
  art=$EXP/eval/$ARM/step$step/test
  rec=$RUN_NAME.step$step.identity
  pids=""
  if [[ $PREDICT -eq 1 && -e "$art/.done" ]]; then
    echo "  predict $step: done already ($art)"
  elif [[ $PREDICT -eq 1 ]]; then
    for ((part = 0; part < PARTS; part++)); do
      # One job predicts the whole config. Several jobs each predict their share of its crops (predict_part.py)
      # and leave a marker; the job that finds every marker marks the checkpoint done.
      if [[ $PARTS -eq 1 ]]; then
        tag=$step data=$DATA mark=$art/.done slice="" finish=""
      else
        tag=${step}_part${part}of$PARTS data='$TMPDIR/predict_part.yaml' mark=$art/.part${part}of$PARTS.done
        if [[ -e $mark ]]; then echo "  predict $step part $part of $PARTS: done already"; continue; fi
        slice="$VENV/bin/python $HERE/predict_part.py $DATA $part $PARTS $data"
        finish="[[ \$(ls $art/.part*of$PARTS.done | wc -l) -lt $PARTS ]] || touch $art/.done"
      fi
      cat > "$JOBS/predict_$tag.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_LAYOUT_OPTIMIZATION=0
export PYTHONPATH=$MIA_TRAIN/src:$MIAO_SRC
export TMPDIR=/scratch/\$USER/lmd3cm_\$LSB_JOBID PYTHONPYCACHEPREFIX=/scratch/\$USER/lmd3cm_\$LSB_JOBID/pyc
mkdir -p "\$TMPDIR"
trap 'rm -rf "\$TMPDIR"' EXIT
$VENV/bin/python -c "import models; assert models.__file__.startswith('$MIA_TRAIN/src/'), models.__file__; print('[mia-train]', '$MIA_TRAIN')"
$VENV/bin/python -c "import miao; assert miao.__file__.startswith('$MIAO_SRC'), miao.__file__; print('[miao]', miao.__file__)"
cd $MIA_TRAIN
RUN=\$(ls -dt $PATTERN*/ | head -1); RUN=\${RUN%/}
test -n "\$RUN"
mkdir -p $art
$slice
$VENV/bin/python src/predict.py \$RUN --step $step --data-config $data --out $art --argmax --no-truth --cover-box
touch $mark
$finish
EOF
      slots=$PREDICT_SLOTS gpus=1
      if [[ " $PREDICT_BIG_PARTS " == *" $part "* ]]; then slots=$PREDICT_BIG_SLOTS gpus=$PREDICT_BIG_GPUS; fi
      args=(-q "$PREDICT_QUEUE" -gpu "num=$gpus" -n "$slots" -W "$WALL")
      [[ -n "$AFTER" && ! -d "$run/checkpoints/step_$step" ]] && args+=(-w "done($AFTER)")   # not saved yet
      pids="$pids $(submit "lmd3cm_p_${ARM}_$tag" "$JOBS/predict_$tag.sh" "${args[@]}")"
    done
    echo "  predict $step on $PREDICT_QUEUE, wall $WALL: job$pids -> $art"
  fi
  if [[ $SCORE -eq 1 ]]; then
    if [[ -n "$BOARD" ]]; then dest="--leaderboard $BOARD --no-scored --scratch $EXP/eval/scratch${TAG:+/$TASK}/\$REC"
    else dest="--scored-out $TASK_DIR/scored/\$REC --scratch $TASK_DIR/scorescratch/\$REC"; fi
    cat > "$JOBS/score_$step.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPYCACHEPREFIX=/scratch/\$USER/lmd3cm_\$LSB_JOBID/pyc
trap 'rm -rf "/scratch/\$USER/lmd3cm_\$LSB_JOBID"' EXIT
test -e $art/.done
RUN=\$(ls -dt $PATTERN*/ | head -1); RUN=\${RUN%/}
REC=\$(basename "\$RUN").step$step.identity
cd $EVALS
$VENV/bin/mia-evals score configs/$TASK/identity.toml --test $art --run-dir \$RUN \\
  $dest
EOF
    args=(-n 8 -W 1:00)
    [[ -z "$SCORE_QUEUE" ]] || args+=(-q "$SCORE_QUEUE")
    deps=$SCORE_AFTER; for pid in $pids; do [[ $pid == DRYRUN ]] || deps="$deps $pid"; done
    [[ -z "${deps// /}" ]] || args+=(-w "$(printf 'done(%s) && ' $deps | sed 's/ && $//')")
    sid=$(submit "lmd3cm_s_${ARM}${TAG}_$step" "$JOBS/score_$step.sh" "${args[@]}")
    echo "  score   $step: job $sid -> record $rec${TAG:+ in the table of $TASK}"
  fi
done
