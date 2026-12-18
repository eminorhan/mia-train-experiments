#!/usr/bin/env bash
# generative_pretraining: submit one arm to one H100 node.
#
#   bash generative_pretraining/submit.sh --smoke 1a_hemibrain     # 40 steps in the run's own layout, then 2 samples
#   bash generative_pretraining/submit.sh 1a_hemibrain             # the run; a resubmission continues it (--resume)
#   bash generative_pretraining/submit.sh --dry-run [--smoke] 1a_hemibrain   # write the job script, submit nothing
#
# A job runs read-only copies of one mia-train commit and one miao commit, and stops unless those are the
# code it imported. Job scripts and LSF logs go to jobs/ and run directories to runs/ under this experiment's
# directory on /nrs; a smoke's go to jobs/smoke/ and runs/smoke/.
# The run reads a copy of its config and data configs made at its first submission (jobs/frozen/<arm>/), so a
# later edit in the checkout does not reach a requeued or resubmitted run. Remove that folder to relaunch
# with changed configs.
# The smoke is not chained to the run: read its step time and memory first, then submit the run.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PINS=/nrs/scicompsoft/orhane/probes
MIA_TRAIN=${MIA_TRAIN:-$PINS/mia-train-pinned/b57d1f9}   # the commit that adds flow_matching and src/sample.py
MIAO_SRC=${MIAO_SRC:-$PINS/miao-pinned/f5d14db/src}      # miao 0.6.0
VENV=/groups/scicompsoft/home/orhane/myvenv
PROJECT=miaai
EXP=/nrs/scicompsoft/orhane/mia-train-experiments/generative_pretraining
QUEUE=${QUEUE:-gpu_h100}
SLOTS_PER_GPU=${SLOTS_PER_GPU:-2}    # 40 GB of host memory per slot on this queue
WALL=${WALL:-24:00}

DRY=0 SMOKE=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --dry-run) DRY=1 ;;
    --smoke) SMOKE=1 ;;
    -*) echo "unknown flag $1" >&2; exit 2 ;;
    *) NAME=$1 ;;
  esac
  shift
done
: "${NAME:?usage: submit.sh [--dry-run] [--smoke] <config name without .toml>}"
CONFIG="$HERE/$NAME.toml"
[[ -f $CONFIG ]] || { echo "no such config: $CONFIG" >&2; exit 2; }
[[ -d $MIA_TRAIN/src && -d $MIAO_SRC/miao ]] || { echo "no mia-train at $MIA_TRAIN or no miao at $MIAO_SRC" >&2; exit 2; }
GPUS=$(sed -n 's/^dp_shard = \([0-9][0-9]*\).*/\1/p' "$CONFIG" | head -1)

if (( SMOKE )); then
  TAG=smoke_$NAME; LOGS=$EXP/jobs/smoke; RUNS=$EXP/runs/smoke; WALL=1:00; RERUN=()
  mkdir -p "$LOGS" "$RUNS"
  USED=$LOGS/$TAG.toml
  sed -e "s/^experiment_name = .*/experiment_name = \"smoke_genpt__$NAME\"/" \
      -e 's/^max_steps = .*/max_steps = 40/'   -e 's/^warmup_steps = .*/warmup_steps = 4/' \
      -e 's/^val_every = .*/val_every = 20/'   -e 's/^checkpoint_every = .*/checkpoint_every = 40/' \
      -e 's/^log_every = .*/log_every = 10/' "$CONFIG" > "$USED"
  TRAIN_ARGS="--output-root $RUNS"
else
  TAG=$NAME; LOGS=$EXP/jobs; RUNS=$EXP/runs; RERUN=(-r)
  FROZEN=$LOGS/frozen/$NAME
  USED=$FROZEN/$NAME.toml
  if [[ ! -f $USED ]] && (( ! DRY )); then
    mkdir -p "$FROZEN"
    sed -n 's/^config_path = "\(.*\)"$/\1/p' "$CONFIG" | sort -u | while read -r yaml; do cp "$yaml" "$FROZEN/"; done
    sed "s|^config_path = \".*/\([^/]*\)\"$|config_path = \"$FROZEN/\1\"|" "$CONFIG" > "$USED"
    chmod a-w "$FROZEN"/*
  fi
  (( DRY )) && [[ ! -f $USED ]] && USED=$CONFIG
  TRAIN_ARGS="--output-root $RUNS --resume"
fi

CMD=$LOGS/$TAG.sh
cat > "$CMD" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=$SLOTS_PER_GPU MKL_NUM_THREADS=$SLOTS_PER_GPU OPENBLAS_NUM_THREADS=$SLOTS_PER_GPU
export TORCHINDUCTOR_LAYOUT_OPTIMIZATION=0   # as every compiled run of ours sets it
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MONITOR=
SCRATCH=/scratch/\${USER:-\$(id -un)}/genpt_\${LSB_JOBID:-manual}
mkdir -p "\$SCRATCH"
trap '[[ -n \$MONITOR ]] && kill \$MONITOR 2>/dev/null; rm -rf "\$SCRATCH"' EXIT TERM
export PYTHONPYCACHEPREFIX=\$SCRATCH/pyc TORCHINDUCTOR_CACHE_DIR=\$SCRATCH/inductor
export PYTHONPATH=$MIA_TRAIN/src:$MIAO_SRC
echo "== \$(hostname) \$(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
$VENV/bin/python -c "import models; assert models.__file__.startswith('$MIA_TRAIN/src/'), models.__file__; print('[mia-train]', '$MIA_TRAIN')"
$VENV/bin/python -c "import miao; assert miao.__file__.startswith('$MIAO_SRC'), miao.__file__; print('[miao]', miao.__file__)"
cd $MIA_TRAIN
EOF
if (( SMOKE )); then
  cat >> "$CMD" <<EOF
# GPU memory and utilization every 5 s: what the smoke is for, besides the step time in the [train] lines.
GPU_CSV=$LOGS/${TAG}_gpu_\${LSB_JOBID:-manual}.csv
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 > "\$GPU_CSV" &
MONITOR=\$!
$VENV/bin/torchrun --standalone --nproc_per_node=$GPUS src/train.py --config $USED $TRAIN_ARGS
kill \$MONITOR; MONITOR=
echo "[smoke] per GPU, over the readings with more than 20 GB in use: peak memory (MiB) and mean utilization (%)"
awk -F', ' '\$2 > 20000 { n[\$1]++; u[\$1] += \$3; if (\$2 > m[\$1]) m[\$1] = \$2 }
            END { for (i in n) printf "[smoke]   gpu %s: peak %d MiB, utilization %.0f%% over %d readings\n", i, m[i], u[i] / n[i], n[i] }' "\$GPU_CSV" | sort
RUN=\$(ls -d $RUNS/smoke_genpt__${NAME}_* | tail -1)
echo "[smoke] run directory: \$RUN"
$VENV/bin/python src/sample.py "\$RUN" --out $EXP/eval/samples/smoke/\$(basename "\$RUN") --num-samples 2 --batch-size 2
EOF
else
  echo "$VENV/bin/torchrun --standalone --nproc_per_node=$GPUS src/train.py --config $USED $TRAIN_ARGS" >> "$CMD"
fi
chmod +x "$CMD"

ARGS=(-P "$PROJECT" -q "$QUEUE" -gpu "num=$GPUS" -n "$((SLOTS_PER_GPU * GPUS))" -W "$WALL" "${RERUN[@]}"
      -J "genpt_$TAG" -cwd "$MIA_TRAIN" -o "$LOGS/genpt_${TAG}_%J.log" -e "$LOGS/genpt_${TAG}_%J.err")
if (( DRY )); then
  { printf 'bsub'; printf ' %q' "${ARGS[@]}"; printf ' %q\n' "bash '$CMD'"; }
else
  # `timeout`: a queue can hold a submission that asks for more than its 12 slots per GPU, for minutes.
  timeout 60 bsub "${ARGS[@]}" "bash '$CMD'"
fi
echo "job script: $CMD"
