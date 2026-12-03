# lmd_ssl_v3 encoders on CellMap organelle semantic segmentation (task version 2)

The experiment fine-tunes lmd_ssl_v3 encoders with `semantic_seg` on the fit volumes of mia-evals' task
`cellmap_organelle_semantic_v2` and scores them on its test crops (mean IoU over 48 classes). It follows
[`lmd_ssl_v2_cellmap`](../lmd_ssl_v2_cellmap/), which used version 1 of the task, and keeps what scored best
there (its arm `3b_simmim_lvd_native_dice`): each dataset's native voxel size and a cross-entropy + Dice loss.

**Status on 2026-12-02:** the first encoder is fine-tuned and scored (see "Runs" and "Results"). Both runs are
on mia-evals' leaderboard, five checkpoints each: `1a_base_250k` on `cellmap_organelle_semantic_v2` and
`1a_base_250k_task_v1` on `cellmap_organelle_semantic_v1`. The scores of `1a_base_250k` on version 1's test crops
are only on the experiment's own board on /nrs: a run fine-tuned on version 2's fit split is not an entry of
version 1. The two few-shot runs were submitted on 2026-12-02 and `3b` on 2026-12-03; their scores go to the
experiment's own board.

## Runs

| Config | Encoder | Fit split | Scored on |
| --- | --- | --- | --- |
| `1a_base_250k` | lmd_ssl_v3 `1a_base`, step 250k | `cellmap_organelle_semantic_v2`, 328 of its 330 volumes | its 45 test crops |
| `3b` | lmd_ssl_v2 `1a_simmim_lvd_b32`, step 100k | the same 328 volumes, without intensity windows on the 8-bit stores | the same 45 test crops |
| `1a_base_250k_task_v1` | lmd_ssl_v3 `1a_base`, step 250k | `cellmap_organelle_semantic_v1`, 226 of its 228 crops | its 43 test crops |
| `1a_base_250k_task_fewshot_v1` | the same | `cellmap_organelle_semantic_fewshot_v1`, its 17 crops | its 193 test crops |
| `3b_task_fewshot_v1` | lmd_ssl_v2 `1a_simmim_lvd_b32`, step 100k | the same 17 crops, without intensity windows | the same 193 test crops |

The first three use the recipe of `lmd_ssl_v2_cellmap`'s `3b_simmim_lvd_native_dice_25k`: 25k steps, warmup 3k,
learning rate 3e-4, cross-entropy + Dice 1:1, the UNETR head, one node (global batch 8), a checkpoint every 5k
steps. Only the encoder checkpoint and the data config differ from that config.

`3b` is `lmd_ssl_v2_cellmap`'s 3b on this experiment's task and code: the lmd_ssl_v2 encoder beside
`1a_base_250k`, from which it differs only in the encoder and in the normalization. Its 8-bit volumes are read
as values / 255, as that encoder pretrained on them. The 38 fit volumes of 16-bit stores (seven datasets) keep
their window, since such a store cannot be read without one.

The two few-shot runs use the same recipe with 10k steps, a warmup of 1k and a checkpoint every 1k, and all ten
checkpoints of each are scored. `3b_task_fewshot_v1` is `lmd_ssl_v2_cellmap`'s 3b on this experiment's code: the
lmd_ssl_v2 encoder, with the volumes read as 8-bit values / 255, as 3b read them and as that encoder pretrained
on these datasets. The two runs differ only in the encoder and in that normalization. The few-shot test split
needs 6,936 prediction tiles per checkpoint (version 1 needs 1,613), so 12 jobs share each checkpoint's crops
(`PREDICT_PARTS=12`).

`1a_base_250k_task_v1` places the encoder beside `lmd_ssl_v2_cellmap`'s rows. It trains on that experiment's
crops with that experiment's weights. Besides the encoder, it differs from 3b in three ways: the volumes are
read through the intensity windows (3b read 8-bit values / 255), the code is the current one (miao 0.5.0), and
the run is on H200 GPUs (3b ran on B300s).

All five checkpoints of a run (5k to 25k) are scored on the test crops, one record each, as in
`lmd_ssl_v2_cellmap`. The fit split is the training set, so it cannot choose a checkpoint.

`1a_base_250k` is also scored on version 1's test crops (`score.sh 1a_base_250k --score-only --task
cellmap_organelle_semantic_v1`). Version 1's 43 test crops are among version 2's 45, with the same prediction
boxes, and no volume of version 2's fit split intersects a test crop, so the same predictions are scored again.
That gives three models on the same 43 crops:

| Model | Encoder | Fit split |
| --- | --- | --- |
| `lmd_ssl_v2_cellmap`'s `3b_simmim_lvd_native_dice_25k` | lmd_ssl_v2 | version 1 |
| `1a_base_250k_task_v1` | lmd_ssl_v3 | version 1 |
| `1a_base_250k` | lmd_ssl_v3 | version 2 |

The second against the first shows what the encoder adds, with the three differences named above. The third
against the second shows what the larger fit split adds: those two runs differ only in the fit split and its
weights.

## Results

Mean IoU over the 48 classes, pooled over the test crops. One run per model, scored on 2026-12-02.

On version 1's 43 test crops:

| Fine-tune step | `lmd_ssl_v2_cellmap` 3b | `1a_base_250k_task_v1` | `1a_base_250k` |
| --- | --- | --- | --- |
| 5k | 0.3115 | 0.4315 | 0.4010 |
| 10k | 0.4596 | 0.4943 | 0.5220 |
| 15k | 0.5057 | 0.4945 | 0.5150 |
| 20k | 0.4718 | 0.4946 | 0.5023 |
| 25k | 0.4576 | 0.4332 | 0.4591 |

On version 2's 45 test crops, `1a_base_250k` scores 0.4014, 0.5178, 0.4969, 0.4815 and 0.4304 at those steps.

- **The encoder** is ahead at 5k (+0.120). From 10k on the two encoders are level: +0.006 on average, and the
  sign changes from step to step.
- **The larger fit split** adds 0.020 on average from 10k on, and is ahead at each of those four steps. Of that,
  0.012 is in the 12 nucleus classes and 0.005 in the 3 peroxisome classes.
- These are single runs. In `lmd_ssl_v2_cellmap` a second seed changed the score by 0.02 to 0.23 at the same
  step, so a difference of a few hundredths is not resolved.

## The crops

[The crops page](https://fileglancer.int.janelia.org/files/dLLjve-fpPGXhnVi/nrs/scicompsoft/orhane/mia-evals/cellmap_organelle_semantic_v2/crops/crops.html)
has one card per volume of the task: a picture, what is annotated, and a neuroglancer view. It opens on the
Janelia network, without a login.

## What changed from the previous task

| | `cellmap_organelle_semantic_v1` | `cellmap_organelle_semantic_v2` |
| --- | --- | --- |
| Test crops | 43, in 16 datasets | 45, in 17 datasets: version 1's 43, `jrc_mus-kidney` 558 and `jrc_mus-salivary-1` 509 |
| Fit volumes | 228 crops, in 22 datasets | 330, in 34 datasets: version 1's 228, 87 more crops and 15 label layers |
| ... fully annotated | 167 | 186 |
| ... partially annotated | 61 | 144 |
| Regions annotated more than once | their 13 crops are in neither split | all 17 of their annotations are fit crops; none is a test crop |
| Intensity window per volume | none: 8-bit values / 255 | the volume's p0.1-p99.9 window, the one lmd_ssl_v3 pretrained with |
| Fewshot companion task | yes | no |

Terms:

- A *volume* is one entry of a data config: a crop with its label array.
- A crop is *fully annotated* when the annotators ruled on all 48 scored classes over the whole crop. A class
  that does not occur in it is annotated as absent. Test crops are fully annotated, in both versions.
- A *label layer* is one layer of a salamander annotation crop, which is not a CellMap ground-truth crop. It
  paints a whole organelle, or parts of one, with CellMap's class ids and leaves the rest unannotated.

The 102 new fit volumes:

- **47 crops** of the eight CellMap datasets LMD added in November 2026 (`jrc_mus-cortex-2`, `-3`, `-4`,
  `jrc_mus-heart-4`, `-6`, `jrc_mus-kidney-4`, `jrc_mus-liver-8`, `jrc_mus-salivary-1`). Most paint only the
  cell outline.
- **26 crops** read in place from CellMap's own tree, `/nrs/cellmap/data`: crops LMD does not hold whose labels
  are public (`jrc_mus-kidney` 9, `jrc_mus-liver` 16, `jrc_hela-3` 1).
- **13 crops** that version 1 set aside: the regions annotated more than once.
- **1 crop**, 1086 of a C. elegans embryo (`jrc_celegans-20250414`), which LMD holds outside its CellMap folders.
- **15 label layers** of 11 salamander annotation crops (`jrc_amphiuma-means-liver-1`, `jrc_axolotl-heart-1`,
  `jrc_axolotl-liver-2`): 6 whole-mitochondria layers, 5 nucleus layers and 4 chromatin layers. A nucleus crop's
  nucleus and chromatin layers are two volumes on the same box.

mia-evals' `docs/cellmap.md` (section "Version 2") has the rules of the split and the per-dataset counts.

## What changed in the experiment

Compared with `lmd_ssl_v2_cellmap`:

- **One task, one setting.** The regular task only, at native resolution, with cross-entropy + Dice. A second
  config per encoder may repeat the run on version 1 of the task, for comparison with `lmd_ssl_v2_cellmap`.
- **Weights.** A volume that paints only whole organelles, only the cell outline or a single structure has weight
  0.25, and so has a salamander crop, whose label layers share it. Every other volume has weight 1: the fully
  annotated crops with part-level classes, and one crop with a part-level class on every voxel. In
  `lmd_ssl_v2_cellmap` only the crops holding whole-organelle ids alone had 0.25. The annotations of one
  re-annotated region share one crop's weight. The 0.25 group is 16.8% of the training windows.
- **Intensity.** Every volume is read through its window (see the table).
- **Code.** miao 0.5.0 and the mia-train commit that goes with it, from the read-only copies named in the
  repository README.

## Files

- `make_data_configs.py` (run with `make_data_configs.sh` in a bsub job) writes the data configs from the task's
  data configs in mia-evals. Edit the generator, not the configs.
- `data_configs/train_native.yaml`: 328 of the 330 fit volumes, without bounding boxes. A window is centered on
  a crop, and labels outside the crop are -1 (`label_fill`), which the loss ignores. The loader cannot center a
  256^3 window inside the image for `jrc_hela-2` crop 7 and `jrc_mus-kidney` crop 147, as in `lmd_ssl_v2_cellmap`.
- `data_configs/predict_native.yaml`: the 45 test crops, each widened by half a window of context (shifted
  inward at the image's faces).
- `data_configs/train_native_task_v1.yaml`, `predict_native_task_v1.yaml`: the same for version 1 of the task
  (`make_data_configs.sh cellmap_organelle_semantic_v1`): the volumes, boxes and weights of `lmd_ssl_v2_cellmap`'s
  native configs, with an intensity window on every volume.
- `data_configs/train_native_task_fewshot_v1.yaml`, `predict_native_task_fewshot_v1.yaml`: the same for the
  few-shot task (`make_data_configs.sh cellmap_organelle_semantic_fewshot_v1`). The files ending in `_nowindow`
  hold the same volumes without an intensity window (`--no-window`), for the lmd_ssl_v2 encoder.
- `data_configs/train_native_nowindow.yaml`, `predict_native_nowindow.yaml`: version 2's volumes for the
  lmd_ssl_v2 encoder (`make_data_configs.sh cellmap_organelle_semantic_v2 --no-window`): no window on the 8-bit
  stores; the 16-bit stores keep theirs.
- `<config>.toml`: one run each.
- `submit.sh <config>`: a 20-step smoke run, then the run on one node (`QUEUE=gpu_h200` for an H200 node; the
  default is `gpu_b300`). The run reads copies of its configs, frozen at its first submission.
- `score.sh <config> --steps 5000,...`: one prediction job per checkpoint and a scoring job after it. The run's
  data config picks the task. Without `BOARD` the records go to mia-evals' leaderboard, with the scored copies
  its views show; `BOARD=<folder>` sends them to a board outside it. `--score-only` scores predictions that
  exist. `--task <task>` scores a run's predictions on another task's test crops (only with `BOARD`).
  `PREDICT_PARTS=<n>` predicts each checkpoint with n jobs; `predict_part.py` gives each job its share of the
  crops, balanced by tiles.

Job logs, runs, predictions, the experiment's board (`eval/board/`) and probes are in
`/nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_cellmap/`.
