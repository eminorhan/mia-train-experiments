#!/usr/bin/env bash
# lmd_ssl_v3_cellmap: submit one fine-tune to one GPU node, optionally gated on a 20-step smoke run.
#
#   bash lmd_ssl_v3_cellmap/submit.sh 1a_base_250k               # smoke, then the real run chained on `done(smoke)`
#   bash lmd_ssl_v3_cellmap/submit.sh --dry-run 1a_base_250k     # write the job scripts, print the bsub lines
#   bash lmd_ssl_v3_cellmap/submit.sh --smoke 1a_base_250k       # smoke only
#   bash lmd_ssl_v3_cellmap/submit.sh --no-smoke 1a_base_250k    # real run only; resubmitting after a wall-time
#                                                                # kill continues via --resume
#   QUEUE=gpu_h200 bash lmd_ssl_v3_cellmap/submit.sh 1a_base_250k   # on an H200 node instead of a B300 node
#   HOSTS=i03u22 bash lmd_ssl_v3_cellmap/submit.sh 1a_base_250k     # on that node only
#
# lmd_ssl_v3/submit.sh for one-node runs, with this experiment's paths, job names, pins (mia-train, miao) and wall
# time. As there:
#   - Each job keeps its Python and compile caches in node-local scratch and deletes them when it ends.
#   - An arm's configs are frozen at its first real submission: its TOML and the data config it names are copied
#     to jobs/frozen/<arm>/, and the arm's jobs read the copies, also after a requeue or a resubmission. Edits in
#     the checkout no longer reach that arm. To launch it again with changed configs, remove jobs/frozen/<arm>/.
#   - Each job starts by checking that every store of its data config exists: a store that its owner moved would
#     otherwise read as zeros, with no error.
# Everything lands in this experiment's directory on /nrs: jobs/ (LSF logs, the generated job scripts and the
# frozen configs) and runs/ (run directories via --output-root); smoke artifacts go under jobs/smoke/ and
# runs/smoke/. A dry run writes its scripts and config copies under jobs/dryrun/, never over a real job's files.
# If the smoke fails, the chained real job stays PEND forever: `bkill` it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
# The mia-train the job runs: a read-only copy of one commit (git archive), so that work in the checkout cannot
# reach a run that starts, requeues or resumes later. The job stops unless it is the mia-train imported.
# a1812c2 = the commit that goes with miao 0.5.0.
MIA_TRAIN=${MIA_TRAIN:-/nrs/scicompsoft/orhane/probes/mia-train-pinned/a1812c2}
VENV=/groups/scicompsoft/home/orhane/myvenv
PROJECT=miaai
EXP=/nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_cellmap   # this experiment's home on /nrs
RUNS=$EXP/runs
LOGS=$EXP/jobs                      # LSF logs AND the generated job scripts
SMOKE_LOGS=$LOGS/smoke              # the smoke's config, script and logs
SMOKE_RUNS=$RUNS/smoke              # the smoke's run directories
# gpu_b300 or gpu_h200. The run fits an H200 (peak 99.8 of 139.8 GiB, measured 2026-11-30) at about half a
# B300's speed.
QUEUE=${QUEUE:-gpu_b300}
# Slots per GPU (a slot = one core with two threads, and 40 GiB): 1 on H200, 2 on B300. On H200 a run keeps its
# 96-slot pace at 8 slots (measured 2026-12-06: about 10 busy threads, peak 235 GiB of the 320 GiB limit). On B300
# this recipe kept 18 to 19 threads busy at 96 slots; fewer slots are not measured there yet.
if [[ $QUEUE == gpu_h200 ]]; then SLOTS_PER_GPU=${SLOTS_PER_GPU:-1}; else SLOTS_PER_GPU=${SLOTS_PER_GPU:-2}; fi
SMOKE_GPUS=${SMOKE_GPUS:-1}         # the smoke's GPUs; its derived config gets dp_shard = SMOKE_GPUS
HOSTS=${HOSTS:-}                    # the node(s) the jobs may run on (bsub -m), to keep a run off a node; empty = any
# The miao the job imports: a read-only copy of one commit of our fork (github.com/eminorhan/miao), first on
# PYTHONPATH; the job stops unless it is the miao imported. c53052d = miao 0.5.0.
MIAO_SRC=${MIAO_SRC:-/nrs/scicompsoft/orhane/probes/miao-pinned/c53052d/src}
THREADS="export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4"
# inductor's layout optimisation can hand cuDNN SDPA a query with a non-unit last stride under compile, killing
# the run at step 1; every compiled run of ours sets this.
COMPILE_ENV="export TORCHINDUCTOR_LAYOUT_OPTIMIZATION=0"

DRY=0 SMOKE=1 REAL=1
while [[ $# -gt 0 ]]; do
  case $1 in
    --dry-run) DRY=1 ;;
    --smoke) REAL=0 ;;
    --no-smoke) SMOKE=0 ;;
    -*) echo "unknown flag $1" >&2; exit 2 ;;
    *) NAME=$1 ;;
  esac
  shift
done
: "${NAME:?usage: submit.sh [--dry-run] [--smoke|--no-smoke] <config name without .toml>}"
CONFIG="$HERE/$NAME.toml"
[[ -f $CONFIG ]] || { echo "no such config: $CONFIG" >&2; exit 2; }
GEN=$LOGS; if (( DRY )); then GEN=$LOGS/dryrun; fi   # where this call writes job scripts and config copies
mkdir -p "$RUNS" "$LOGS" "$SMOKE_RUNS" "$SMOKE_LOGS" "$GEN/smoke"

# The run's layout, from its [parallelism] section: one node.
dim () { sed -n "s/^$1 = \([0-9][0-9]*\).*/\1/p" "$CONFIG" | head -1; }
GPUS=$(( $(dim dp_shard) * $(dim tp) ))
if (( $(dim dp_replicate) != 1 )); then echo "$NAME: dp_replicate > 1; this script submits one-node runs" >&2; exit 2; fi
# 25k steps took 4.7 h on a B300 node (lmd_ssl_v2_cellmap's 3b) and should take about 9 h on an H200 node (from
# one GPU's speed). `-r` plus `--resume` turns a node failure into a requeue from the last checkpoint.
WALL=${WALL:-24:00}

jobid () { grep -o 'Job <[0-9]*>' | head -1 | tr -dc 0-9; }

# data_config <toml>: the data config a run config names
data_config () {
  local yaml
  yaml=$(sed -n 's/^config_path = "\(.*\)"$/\1/p' "$1" | sort -u)
  [[ -f $yaml ]] || { echo "$1: expected one existing data config, found: $yaml" >&2; exit 2; }
  echo "$yaml"
}

# freeze <dir> <keep>: copy the arm's TOML and its data config into <dir>, point the copied TOML at the copied
# data config, and print the copied TOML. With keep = 1 an existing copy is left as it is, and its files are
# read-only; with keep = 0 (a dry run) the copy is written again on every call.
freeze () {
  local dir=$1 keep=$2 toml=$1/$NAME.toml yaml copy
  yaml=$(data_config "$CONFIG") || exit 2      # explicit: `set -e` does not reach into a $(...) call
  copy=$dir/$(basename "$yaml")
  if (( keep )) && [[ -f $toml ]]; then
    if ! { cmp -s "$yaml" "$copy" && sed "s|^config_path = .*|config_path = \"$copy\"|" "$CONFIG" | cmp -s - "$toml"; }; then
      echo "NOTE: $NAME.toml or its data config changed after this arm was frozen; it keeps the copies in $dir" >&2
    fi
  else
    { mkdir -p "$dir" && cp -f "$yaml" "$copy" &&
      sed "s|^config_path = .*|config_path = \"$copy\"|" "$CONFIG" > "$toml.tmp" && mv -f "$toml.tmp" "$toml"; } || exit 2
    if (( keep )); then chmod a-w "$toml" "$copy" || exit 2; fi
  fi
  echo "$toml"
}

# write_cmd <dir> <tag> <config> <gpus> <tail args...>: the script bsub runs, written into <dir>
write_cmd () {
  local dir=$1 tag=$2 cfg=$3 procs=$4; shift 4
  local cmd="$dir/$tag.sh" yaml
  yaml=$(data_config "$cfg") || exit 2
  { echo "#!/usr/bin/env bash"
    echo "set -euo pipefail"
    # First, a few seconds: every store of the data config must exist. Looked at twice before giving up: a share
    # not mounted yet can look absent once.
    echo "[[ -r '$yaml' ]] || { echo '[data] cannot read $yaml'; exit 1; }"
    echo "missing () { sed -n 's/^ *path: *//p' '$yaml' | sort -u | while read -r p; do [[ -e \$p ]] || echo \"\$p\"; done; }"
    echo 'bad=$(missing); if [[ -n $bad ]]; then sleep 30; bad=$(missing); fi'
    echo 'if [[ -n $bad ]]; then echo "[data] not starting: these stores are missing"; echo "$bad"; exit 1; fi'
    echo "echo \"[data] the \$(sed -n 's/^ *path: *//p' '$yaml' | sort -u | wc -l) stores of $(basename "$yaml") exist\""
    echo "$THREADS"
    echo "$COMPILE_ENV"
    echo "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    # Node-local scratch for the caches, removed when the job ends.
    echo 'SCRATCH=/scratch/${USER:-$(id -un)}/lmd3cm_${LSB_JOBID:-manual}'
    echo 'mkdir -p "$SCRATCH"'
    echo "trap 'rm -rf \"\$SCRATCH\"' EXIT TERM"
    echo 'export PYTHONPYCACHEPREFIX=$SCRATCH/pyc TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor'
    echo "export PYTHONPATH=$MIA_TRAIN/src:$MIAO_SRC\${PYTHONPATH:+:\$PYTHONPATH}"
    echo "$VENV/bin/python -c \"import models; assert models.__file__.startswith('$MIA_TRAIN/src/'), models.__file__; print('[mia-train]', '$MIA_TRAIN')\""
    echo "$VENV/bin/python -c \"import miao; assert miao.__file__.startswith('$MIAO_SRC'), miao.__file__; print('[miao]', miao.__file__)\""
    printf 'cd %q\n' "$MIA_TRAIN"
    printf '%s --standalone --nproc_per_node=%s src/train.py --config %q %s\n' \
      "$VENV/bin/torchrun" "$procs" "$cfg" "$*"
  } > "$cmd"
  chmod +x "$cmd"
  echo "$cmd"
}

# submit <logdir> <tag> <cmd> <gpus> <wall> [dependency job id]  -> job id (or DRYRUN)
submit () {
  local logdir=$1 tag=$2 cmd=$3 procs=$4 wall=$5 dep=${6:-}
  local args=(-P "$PROJECT" -q "$QUEUE" -gpu "num=$procs" -n "$((SLOTS_PER_GPU * procs))" -W "$wall" -r
              -J "lmd3cm_$tag" -cwd "$MIA_TRAIN" -o "$logdir/lmd3cm_${tag}_%J.log" -e "$logdir/lmd3cm_${tag}_%J.err")
  [[ -n "$dep" && "$dep" != DRYRUN ]] && args+=(-w "done($dep)")
  [[ -n "$HOSTS" ]] && args+=(-m "$HOSTS")
  if [[ $DRY -eq 1 ]]; then
    { printf 'bsub'; printf ' %q' "${args[@]}"; printf ' %q\n' "bash '$cmd'"; } >&2; echo DRYRUN
  else
    bsub "${args[@]}" "bash '$cmd'" | jobid
  fi
}

# The config the jobs read. A real run reads the arm's frozen copy (made now if there is none; a dry run makes a
# throwaway one). A smoke on its own reads the checkout's file.
USED=$CONFIG
if [[ $REAL -eq 1 ]]; then USED=$(freeze "$GEN/frozen/$NAME" $(( 1 - DRY ))); fi

SMOKE_ID=""
if [[ $SMOKE -eq 1 ]]; then
  # 20 steps on SMOKE_GPUS GPUs, straight from the real config, with a checkpoint, so the smoke exercises what
  # actually runs (the data config, the model, the encoder checkpoint). val_every stays 0: these runs have no
  # [val_data].
  smoke_cfg="$GEN/smoke/smoke_$NAME.toml"
  sed -e "s/^experiment_name = .*/experiment_name = \"smoke_lmd3cm__$NAME\"/" \
      -e 's/^max_steps = .*/max_steps = 20/'     -e 's/^warmup_steps = .*/warmup_steps = 2/' \
      -e 's/^checkpoint_every = .*/checkpoint_every = 20/' \
      -e 's/^samples_per_epoch = .*/samples_per_epoch = 20/' -e "s/^dp_shard = .*/dp_shard = $SMOKE_GPUS/" \
      -e 's/^num_workers = .*/num_workers = 2/'  -e 's/^log_every = .*/log_every = 5/' \
      "$USED" > "$smoke_cfg"
  cmd=$(write_cmd "$GEN/smoke" "smoke_$NAME" "$smoke_cfg" "$SMOKE_GPUS" --output-root "$SMOKE_RUNS")
  SMOKE_ID=$(submit "$SMOKE_LOGS" "smoke_$NAME" "$cmd" "$SMOKE_GPUS" 2:00)
  echo "smoke  $NAME: job $SMOKE_ID  ($cmd)"
fi
if [[ $REAL -eq 1 ]]; then
  cmd=$(write_cmd "$GEN" "$NAME" "$USED" "$GPUS" --output-root "$RUNS" --resume)
  REAL_ID=$(submit "$LOGS" "$NAME" "$cmd" "$GPUS" "$WALL" "$SMOKE_ID")
  echo "real   $NAME: job $REAL_ID, $GPUS GPU(s) on $QUEUE, wall $WALL  ($cmd)${SMOKE_ID:+, starts after done($SMOKE_ID)}"
fi
