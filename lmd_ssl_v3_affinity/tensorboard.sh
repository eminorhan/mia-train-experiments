#!/usr/bin/env bash
# Serve the lmd_ssl_v3_affinity arms in one TensorBoard: the real runs only, smoke runs are never linked.
#
#   bash lmd_ssl_v3_affinity/tensorboard.sh [port]     # default 6006; takes the next free port if that one is in use
#   bash lmd_ssl_v3_affinity/tensorboard.sh --list     # rebuild the links and print them, do not serve
#
# lmd_ssl_v3/tensorboard.sh with this experiment's arms. Builds one link per arm, to the newest run directory of
# that arm, under `tensorboard/` in this experiment's /nrs directory. An arm that starts while TensorBoard is up
# appears once the links are rebuilt: run `--list` in another terminal.
#
# THE ARMS (all: affinity_seg with a UNETR head, patch 8, 250k steps, global batch 32. An arm starts from the
# encoder of the lmd_ssl_v3 arm of the same name at step 250k)
#   1a_base            the base fine-tuning data config: 8 nm, 256^3 patches, size exponent 0.4
#   1b_em              the EM entries of the fine-tuning data
#   1c_exm             the ExM entries of the fine-tuning data
#   1d_res_4to16nm     voxel size drawn per patch from 4 to 16 nm
#   1e_native          every volume at its stored voxel size
#   1f_p384            384^3 patches, on four nodes with one patch per rank
#   1g_data10pct       base data; the encoder pretrained on 10% of every volume's region
#   1h_data1pct        base data; the encoder pretrained on 1% of every volume's region
#   1i_swe0.2          base data; the encoder pretrained with size exponent 0.2
#   1j_swe0.8          base data; the encoder pretrained with size exponent 0.8
#   1k_vithplus        base data; DINOv3 ViT-H+ in place of the ViT-L, on four nodes with one patch per rank
#   1l_mae             base data; the plain ViT-L that MAE pretrained
#   1m_mae_p384        the same on 384^3 patches, on four nodes with one patch per rank
#   1a_base_ft_swe0.2  1a's encoder on the fine-tuning data with size exponent 0.2
#
# WHAT TO READ
#   train/loss, val/loss      Binary cross-entropy on the affinities. Validation is 128 patches drawn fresh from the
#                             fine-tuning data every 10k steps: a progress readout, not a held-out score. Arms with
#                             the same data config and batch per rank draw the same patches at every step (1a, 1g,
#                             1h, 1i, 1j, 1l), so their curves compare step by step; the others do not.
#   train/affinity_accuracy   The head starts cold. Early check: this should leave train/target_positive_rate, the
#                             score of predicting "connected" everywhere, by about step 3k, as it did in
#                             lmd_ssl_v2's affinity arms.
#   grad_norm, lr             Clip 1.0. lr is 3e-4 at step 5k, then linear to 3e-7 at 250k.
#   data_wait_frac            Near 0, with a short spike every 31,250 steps: the loader restarts at an epoch's end.
#                             Every arm but 1c reads the male CNS from a bucket, and a slow bucket shows here.
#   samples_per_s, mfu        Logged by 1k only: the other arms run without the start-up operation count.
set -euo pipefail

EXP=/nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity   # this experiment's home on /nrs
RUNS=$EXP/runs
VIEW=$EXP/tensorboard
VENV=/groups/scicompsoft/home/orhane/myvenv
ARMS=(1a_base 1b_em 1c_exm 1d_res_4to16nm 1e_native 1f_p384 1g_data10pct 1h_data1pct 1i_swe0.2 1j_swe0.8
      1k_vithplus 1l_mae 1m_mae_p384 1a_base_ft_swe0.2)

PORT=6006 LIST=0
for arg in "$@"; do
  case $arg in
    --list) LIST=1 ;;
    [0-9]*) PORT=$arg ;;
    *) echo "unknown argument $arg" >&2; exit 2 ;;
  esac
done

port_busy () { ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$1$"; }
if [[ $LIST -eq 0 ]]; then
  while port_busy "$PORT"; do echo "port $PORT is in use, trying $((PORT + 1))"; PORT=$((PORT + 1)); done
fi

# Replace the links in place rather than removing the directory: a TensorBoard already serving it holds files
# open, and on NFS that leaves the directory undeletable.
mkdir -p "$VIEW"; find "$VIEW" -maxdepth 1 -type l -delete
missing=()
echo "arms found:"
# Only the run directory's own _YYYYMMDD_HHMMSS suffix may follow the arm name, so 1a_base does not match a run of
# 1a_base_ft_swe0.2. Smoke runs live in runs/smoke/ under other names, so they never match.
STAMP="[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]"
for arm in "${ARMS[@]}"; do
  dir=$(ls -dt "$RUNS"/lmd3aff__"$arm"_${STAMP}/ 2>/dev/null | head -1 || true)
  if [[ -n "$dir" && -d "${dir%/}/tensorboard" ]]; then
    ln -sfn "${dir%/}/tensorboard" "$VIEW/$arm"; printf '  %-28s -> %s\n' "$arm" "$(basename "${dir%/}")"
  else
    missing+=("$arm")
  fi
done
(( ${#missing[@]} )) && echo "  not started: ${missing[*]}"
[[ $LIST -eq 1 ]] && exit 0
echo; echo "http://localhost:$PORT"
exec "$VENV/bin/tensorboard" --logdir "$VIEW" --port "$PORT"
