#!/usr/bin/env bash
# generative_pretraining: generate samples from one checkpoint of a run, on one H100 GPU.
#
#   bash generative_pretraining/sample.sh <run directory> <step> [ema|online] [number of samples]
#   AFTER=<job id> bash generative_pretraining/sample.sh ...    # wait for that job (the run) to finish first
#
# Writes one OME-Zarr per sample to eval/samples/<run>/step_<step>[_online]/ under this experiment's directory
# on /nrs (mia-train's src/sample.py: 50 sampler steps, 99 network passes per sample).
set -euo pipefail
RUN=${1:?usage: sample.sh <run directory> <step> [ema|online] [number of samples]}
STEP=${2:?usage: sample.sh <run directory> <step> [ema|online] [number of samples]}
WEIGHTS=${3:-ema}
COUNT=${4:-8}
PINS=/nrs/scicompsoft/orhane/probes
MIA_TRAIN=${MIA_TRAIN:-$PINS/mia-train-pinned/b57d1f9}
MIAO_SRC=${MIAO_SRC:-$PINS/miao-pinned/f5d14db/src}
VENV=/groups/scicompsoft/home/orhane/myvenv
EXP=/nrs/scicompsoft/orhane/mia-train-experiments/generative_pretraining
QUEUE=${QUEUE:-gpu_h100}
AFTER=${AFTER:-}
WAIT=(); [[ -z $AFTER ]] || WAIT=(-w "done($AFTER)")
[[ -n $AFTER || -d $RUN/checkpoints/step_$STEP ]] || { echo "no checkpoint $RUN/checkpoints/step_$STEP" >&2; exit 2; }
NAME=$(basename "$RUN")
SUFFIX=""; [[ $WEIGHTS == ema ]] || SUFFIX=_$WEIGHTS
OUT=$EXP/eval/samples/$NAME/step_$STEP$SUFFIX
LOGS=$EXP/jobs/samples
mkdir -p "$LOGS"
TAG=sample_${NAME}_step_$STEP$SUFFIX
CMD=$LOGS/$TAG.sh
cat > "$CMD" <<EOT
#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
SCRATCH=/scratch/\${USER:-\$(id -un)}/genpt_sample_\${LSB_JOBID:-manual}
mkdir -p "\$SCRATCH"
trap 'rm -rf "\$SCRATCH"' EXIT TERM
export PYTHONPYCACHEPREFIX=\$SCRATCH/pyc
export PYTHONPATH=$MIA_TRAIN/src:$MIAO_SRC
echo "== \$(hostname) \$(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
cd $MIA_TRAIN
$VENV/bin/python src/sample.py "$RUN" --out "$OUT" --step $STEP --weights $WEIGHTS --num-samples $COUNT --batch-size 4
echo "== done \$(date)"
EOT
chmod +x "$CMD"
timeout 60 bsub -P miaai -q "$QUEUE" -gpu "num=1" -n 4 -W 1:00 "${WAIT[@]}" -J "genpt_$TAG" -cwd "$MIA_TRAIN" \
  -o "$LOGS/${TAG}_%J.log" -e "$LOGS/${TAG}_%J.err" "bash '$CMD'"
echo "samples will be in $OUT"
