#!/usr/bin/env bash
# lmd_ssl_v3_affinity: the data configs of the affinity fine-tunes, written into data_configs/.
#
#   copied from lmd-configs (each under a header that says where it came from; the rest is that file, byte for byte)
#     8nm_p256_swe0.4_census20261216.yaml          the base: lmd-configs' fine-tuning config
#     sel-em_8nm_p256_swe0.4_census20261216.yaml   its EM volumes
#     sel-exm_8nm_p256_swe0.4_census20261216.yaml  its ExM volumes
#     4to16nm_p256_swe0.4_up8_census20261216.yaml  each window at one voxel size drawn from 4-16 nm
#     8nm_p384_swe0.4_census20261216.yaml          384^3 inputs
#     8nm_p256_swe0.2_census20261216.yaml          size weighting exponent 0.2
#   derived here from the copy of the base, as lmd_ssl_v3 derived its native config
#     native_p256_swe0.4_census20261216.yaml       every volume at its own stored voxel size
#                                                  (data_configs/make_native.py)
#
# They mirror lmd_ssl_v3's data configs: base, EM, ExM, resolution variability, native resolution, larger inputs,
# size exponent 0.2. The derivation opens every store through miao, so run this in a job:
#
#   cd ~/projects/mia-train-experiments && bsub -P miaai -n 8 -W 1:00 \
#       -o /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/jobs/make_data_configs_%J.log \
#       bash lmd_ssl_v3_affinity/make_data_configs.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=$HERE/data_configs
LMD=/groups/miaai/miaai/lmd-v0.0.1/configs
FROM=$LMD/configs/lmd_ssl_v3/labeled/finetune
PYTHON=/groups/scicompsoft/home/orhane/myvenv/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
# A bucket connection that goes silent for 60 s counts as failed and is retried (the male CNS is read from one).
export TENSORSTORE_CURL_LOW_SPEED_TIME_SECONDS=60
BASE=8nm_p256_swe0.4_census20261216.yaml
mkdir -p "$OUT"

state="commit $(git -C "$LMD" rev-parse --short HEAD)"
[[ -z $(git -C "$LMD" status --short) ]] || state="on top of $state, with changes not committed there at the time of the copy"

# copy <file> <what it is>
copy () {
  local name=$1 what=$2
  [[ -s $FROM/$name ]] || { echo "missing in lmd-configs: $FROM/$name" >&2; exit 1; }
  { echo "# lmd_ssl_v3_affinity data config: $what. Copied on $(date +%F) from lmd-configs,"
    echo "#   $FROM/$name"
    echo "# ($state)."
    echo "# Everything below this header is that file, byte for byte. The header below is lmd-configs' own:"
    echo "# its rebuild command and recipe paths refer to that repo."
    echo "#"
    cat "$FROM/$name"; } > "$OUT/$name"
  echo "copied $name"
}
copy "$BASE"                                     "Base config"
copy sel-em_8nm_p256_swe0.4_census20261216.yaml  "EM config"
copy sel-exm_8nm_p256_swe0.4_census20261216.yaml "ExM config"
copy 4to16nm_p256_swe0.4_up8_census20261216.yaml "Resolution variability (4-16 nm)"
copy 8nm_p384_swe0.4_census20261216.yaml         "Larger inputs (384^3)"
copy 8nm_p256_swe0.2_census20261216.yaml         "Size exponent 0.2"

"$PYTHON" "$OUT/make_native.py" "$OUT/$BASE" "$OUT/native_p256_swe0.4_census20261216.yaml"
ls -la "$OUT"
