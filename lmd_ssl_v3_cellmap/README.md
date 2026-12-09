# lmd_ssl_v3 encoders on CellMap organelle semantic segmentation (task version 2)

The experiment fine-tunes lmd_ssl_v3 encoders with `semantic_seg` on the fit volumes of mia-evals' task
`cellmap_organelle_semantic_v2` and scores them on its test crops (mean IoU over 48 classes). It follows
[`lmd_ssl_v2_cellmap`](../lmd_ssl_v2_cellmap/), which used version 1 of the task, and keeps what scored best
there (its arm `3b_simmim_lvd_native_dice`): each dataset's native voxel size and a cross-entropy + Dice loss.

**Status on 2026-12-09:** seventeen runs are fine-tuned and scored (see "Runs" and "Results"). Seven are on
mia-evals' leaderboard: four on `cellmap_organelle_semantic_v2` (`1a_base_250k`, `1a_base_25k`,
`1a_simmim_lvd_b32_100k`, `1a_simmim_lvd_b32_25k`; five checkpoints each), `1a_base_250k_task_v1` on
`cellmap_organelle_semantic_v1` (five), and the two few-shot runs on `cellmap_organelle_semantic_fewshot_v1` (ten
each). The ten runs added from 2026-12-05 on (`1a_base_50k` to `1a_base_225k`, `1a_simmim_lvd_b32_50k` and
`1a_simmim_lvd_b32_75k`) are scored on the experiment's own board on /nrs only. So are the scores of
`1a_base_250k` on version 1's test crops: a run fine-tuned on version 2's fit split is not an entry of version 1.

All ten pretraining checkpoints of lmd_ssl_v3's `1a_base` (every 25k steps to 250k) and all four of lmd_ssl_v2's
`1a_simmim_lvd_b32` (to 100k) are fine-tuned on `cellmap_organelle_semantic_v2`. The `1a_base` runs at 125k to 225k
were fine-tuned on B300 nodes, every other run on H200 nodes.

## Runs

A config is named after its encoder, `<pretraining arm>_<pretraining step>`, followed by `_task_<task>` when the
task is not `cellmap_organelle_semantic_v2`. Until 2026-12-04 the two lmd_ssl_v2-encoder configs at step 100k were
named `3b` and `3b_task_fewshot_v1`, after `lmd_ssl_v2_cellmap`'s arm; their job logs on /nrs keep those names.

| Config | Encoder | Fit split | Scored on |
| --- | --- | --- | --- |
| `1a_base_250k` | lmd_ssl_v3 `1a_base`, step 250k | `cellmap_organelle_semantic_v2`, 328 of its 330 volumes | its 45 test crops |
| `1a_simmim_lvd_b32_100k` | lmd_ssl_v2 `1a_simmim_lvd_b32`, step 100k | the same 328 volumes, without intensity windows on the 8-bit stores | the same 45 test crops |
| `1a_base_25k` | lmd_ssl_v3 `1a_base`, step 25k | as `1a_base_250k` | the same 45 test crops |
| `1a_simmim_lvd_b32_25k` | lmd_ssl_v2 `1a_simmim_lvd_b32`, step 25k | as `1a_simmim_lvd_b32_100k` | the same 45 test crops |
| `1a_base_50k` | lmd_ssl_v3 `1a_base`, step 50k | as `1a_base_250k` | the same 45 test crops |
| `1a_simmim_lvd_b32_50k` | lmd_ssl_v2 `1a_simmim_lvd_b32`, step 50k | as `1a_simmim_lvd_b32_100k` | the same 45 test crops |
| `1a_base_75k` | lmd_ssl_v3 `1a_base`, step 75k | as `1a_base_250k` | the same 45 test crops |
| `1a_simmim_lvd_b32_75k` | lmd_ssl_v2 `1a_simmim_lvd_b32`, step 75k | as `1a_simmim_lvd_b32_100k` | the same 45 test crops |
| `1a_base_100k` | lmd_ssl_v3 `1a_base`, step 100k | as `1a_base_250k` | the same 45 test crops |
| `1a_base_125k` | lmd_ssl_v3 `1a_base`, step 125k | as `1a_base_250k` | the same 45 test crops |
| `1a_base_150k` | lmd_ssl_v3 `1a_base`, step 150k | as `1a_base_250k` | the same 45 test crops |
| `1a_base_175k` | lmd_ssl_v3 `1a_base`, step 175k | as `1a_base_250k` | the same 45 test crops |
| `1a_base_200k` | lmd_ssl_v3 `1a_base`, step 200k | as `1a_base_250k` | the same 45 test crops |
| `1a_base_225k` | lmd_ssl_v3 `1a_base`, step 225k | as `1a_base_250k` | the same 45 test crops |
| `1a_base_250k_task_v1` | lmd_ssl_v3 `1a_base`, step 250k | `cellmap_organelle_semantic_v1`, 226 of its 228 crops | its 43 test crops |
| `1a_base_250k_task_fewshot_v1` | the same | `cellmap_organelle_semantic_fewshot_v1`, its 17 crops | its 193 test crops |
| `1a_simmim_lvd_b32_100k_task_fewshot_v1` | lmd_ssl_v2 `1a_simmim_lvd_b32`, step 100k | the same 17 crops, without intensity windows | the same 193 test crops |

The first fifteen use the recipe of `lmd_ssl_v2_cellmap`'s `3b_simmim_lvd_native_dice_25k`: 25k steps, warmup 3k,
learning rate 3e-4, cross-entropy + Dice 1:1, the UNETR head, one node (global batch 8), a checkpoint every 5k
steps. Only the encoder checkpoint and the data config differ from that config.

`1a_simmim_lvd_b32_100k` is the lmd_ssl_v2 encoder beside `1a_base_250k`, from which it differs only in the
encoder and in the normalization: the encoder and recipe of `lmd_ssl_v2_cellmap`'s 3b on this experiment's task
and code. Its 8-bit volumes are read as values / 255, as that encoder pretrained on them. The 38 fit volumes of
16-bit stores (seven datasets) keep their window, since such a store cannot be read without one.

The configs at an earlier pretraining step (`1a_base_25k` to `1a_base_225k`, every 25k steps, and
`1a_simmim_lvd_b32_25k`, `_50k`, `_75k`) repeat `1a_base_250k` and `1a_simmim_lvd_b32_100k` with the encoder at
that step, to see what the longer pretraining adds on this task. Each differs from its partner only in the
`[init]` checkpoint.

The two few-shot runs use the same recipe with 10k steps, a warmup of 1k and a checkpoint every 1k, and all ten
checkpoints of each are scored. `1a_simmim_lvd_b32_100k_task_fewshot_v1` is the lmd_ssl_v2 encoder on this
experiment's code, with the volumes read as 8-bit values / 255, as `lmd_ssl_v2_cellmap`'s 3b read them and as
that encoder pretrained on these datasets. The two runs differ only in the encoder and in that normalization.
The few-shot test split needs 6,936 prediction tiles per checkpoint (version 1 needs 1,613), so 12 jobs share
each checkpoint's crops (`PREDICT_PARTS=12`).

`1a_base_250k_task_v1` places the encoder beside `lmd_ssl_v2_cellmap`'s rows. It trains on that experiment's
crops with that experiment's weights. Besides the encoder, it differs from that experiment's 3b in three ways:
the volumes are read through the intensity windows (3b read 8-bit values / 255), the code is the current one
(miao 0.5.0), and the run is on H200 GPUs (3b ran on B300s).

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

Mean IoU over the 48 classes, pooled over the test crops. One run per model.

On version 1's 43 test crops (scored on 2026-12-02):

| Fine-tune step | `lmd_ssl_v2_cellmap` 3b | `1a_base_250k_task_v1` | `1a_base_250k` |
| --- | --- | --- | --- |
| 5k | 0.3115 | 0.4315 | 0.4010 |
| 10k | 0.4596 | 0.4943 | 0.5220 |
| 15k | 0.5057 | 0.4945 | 0.5150 |
| 20k | 0.4718 | 0.4946 | 0.5023 |
| 25k | 0.4576 | 0.4332 | 0.4591 |

- **The encoder** is ahead at 5k (+0.120). From 10k on the two encoders are level: +0.006 on average, and the
  sign changes from step to step.
- **The larger fit split** adds 0.020 on average from 10k on, and is ahead at each of those four steps. Of that,
  0.012 is in the 12 nucleus classes and 0.005 in the 3 peroxisome classes.
- These are single runs. In `lmd_ssl_v2_cellmap` a second seed changed the score by 0.02 to 0.23 at the same
  step, so a difference of a few hundredths is not resolved.

On version 2's 45 test crops, by the encoder's pretraining steps (the number in a config's name). The runs were
scored between 2026-12-02 and 2026-12-09.

lmd_ssl_v2 encoder, `1a_simmim_lvd_b32_<steps>`:

| Fine-tune step | 25k | 50k | 75k | 100k |
| --- | --- | --- | --- | --- |
| 5k | 0.3337 | 0.3527 | 0.3883 | 0.3288 |
| 10k | 0.4603 | 0.4758 | 0.4630 | 0.4480 |
| 15k | 0.5070 | 0.5115 | 0.4891 | 0.4878 |
| 20k | 0.4945 | 0.4936 | 0.4785 | 0.4645 |
| 25k | 0.4602 | 0.4435 | 0.4365 | 0.4382 |
| best | 0.5070 | 0.5115 | 0.4891 | 0.4878 |
| mean, 10k to 25k | 0.4805 | 0.4811 | 0.4668 | 0.4596 |

lmd_ssl_v3 encoder, `1a_base_<steps>`:

| Fine-tune step | 25k | 50k | 75k | 100k | 125k | 150k | 175k | 200k | 225k | 250k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5k | 0.3903 | 0.4106 | 0.3902 | 0.4379 | 0.3834 | 0.4079 | 0.4254 | 0.3959 | 0.4061 | 0.4014 |
| 10k | 0.4809 | 0.5002 | 0.5205 | 0.5158 | 0.4892 | 0.5063 | 0.5181 | 0.5040 | 0.4929 | 0.5178 |
| 15k | 0.5003 | 0.4837 | 0.4940 | 0.4999 | 0.5021 | 0.4961 | 0.4998 | 0.4940 | 0.5089 | 0.4969 |
| 20k | 0.4601 | 0.4597 | 0.4801 | 0.4722 | 0.4475 | 0.4682 | 0.4498 | 0.4598 | 0.4715 | 0.4815 |
| 25k | 0.4253 | 0.4160 | 0.4306 | 0.4288 | 0.4286 | 0.4402 | 0.4141 | 0.4057 | 0.4372 | 0.4304 |
| best | 0.5003 | 0.5002 | 0.5205 | 0.5158 | 0.5021 | 0.5063 | 0.5181 | 0.5040 | 0.5089 | 0.5178 |
| mean, 10k to 25k | 0.4666 | 0.4649 | 0.4813 | 0.4792 | 0.4669 | 0.4777 | 0.4705 | 0.4659 | 0.4776 | 0.4816 |

- **lmd_ssl_v3: no trend with pretraining length.** The ten best checkpoints lie between 0.5002 and 0.5205 (mean
  0.5094, standard deviation 0.0080) and go up and down from one pretraining checkpoint to the next.
- **At a fixed fine-tuning step the ten runs agree more closely.** Their standard deviation is 0.0066 at 15k
  (0.4837 to 0.5089) and 0.014 at 10k (0.4809 to 0.5205). The best checkpoint is the 10k one for seven runs and
  the 15k one for three, so the best-of-five curve mostly traces the 10k scores.
- **lmd_ssl_v2:** the 25k and 50k runs peak at 0.5070 and 0.5115, the 75k and 100k runs at 0.4891 and 0.4878: a
  drop of about 0.02, the size of the up-and-down of lmd_ssl_v3.
- **Where the gaps come from.** At 10k the pixel accuracy of the ten lmd_ssl_v3 runs is 0.891 to 0.901. In the
  four pairs of runs compared class by class, the mean-IoU gap came from 11 to 14 of the 48 classes moving by more
  than 0.05 (nuclear pores, mitochondrial ribosomes, lysosomes, peroxisomes among them), a different set in each
  pair.
- **Reading.** Beyond 25k steps the effect of pretraining length on this task is below what single runs resolve.
  No config was run twice in this experiment. In `lmd_ssl_v2_cellmap` a second seed changed the score by 0.02 to
  0.23 at the same step.
- **Hardware.** The five lmd_ssl_v3 runs fine-tuned on B300 nodes (125k to 225k) have a mean best checkpoint of
  0.5079, the five on H200 nodes 0.5109.
- **The encoders at their last checkpoint** (`1a_base_250k` against `1a_simmim_lvd_b32_100k`): the lmd_ssl_v3
  encoder is ahead by 0.07 at 5k and 10k, by 0.01 to 0.02 at 15k and 20k, and behind by 0.01 at 25k. Its best
  checkpoint (0.5178 at 10k) is 0.030 above the lmd_ssl_v2 encoder's (0.4878 at 15k).
- Seven of the 45 crops hold only extracellular space. From 10k on every run scores 1.0 on all seven, except
  `1a_base_50k` at 25k and `1a_base_150k` at 10k and 25k, each on one of them.

Two plots are in the experiment's folder on /nrs: `probes/v2_test_curves_20261204/v2_test_curves.png` (the 25k and
last-checkpoint runs against the fine-tuning step) and
`probes/v2_best_by_pretraining_steps_20261206/v2_best_by_pretraining_steps.png` (each run's best checkpoint
against the encoder's pretraining steps).

On the few-shot task's 193 test crops (scored on 2026-12-03):

| Fine-tune step | `1a_simmim_lvd_b32_100k_task_fewshot_v1` | `1a_base_250k_task_fewshot_v1` |
| --- | --- | --- |
| 1k | 0.1289 | 0.2078 |
| 2k | 0.2532 | 0.2963 |
| 3k | 0.3018 | 0.3091 |
| 4k | 0.3292 | 0.2934 |
| 5k | 0.3360 | 0.2882 |
| 6k | 0.3230 | 0.2903 |
| 7k | 0.3180 | 0.2924 |
| 8k | 0.3086 | 0.2861 |
| 9k | 0.2895 | 0.2783 |
| 10k | 0.2887 | 0.2805 |

- The lmd_ssl_v3 encoder is ahead through 3k and behind from 4k on. Its best checkpoint (0.3091 at 3k) is 0.027
  below the lmd_ssl_v2 encoder's (0.3360 at 5k).
- Both runs decline after their best checkpoint and end within 0.01 of each other at 10k.
- Single runs again, and the two also differ in how the volumes are normalized.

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
  default is `gpu_b300`). The run reads copies of its configs, frozen at its first submission. It asks for 1 slot
  per GPU on H200 nodes and 2 on B300 nodes (`SLOTS_PER_GPU`). On H200 a run keeps its 96-slot pace at 8 slots
  (measured 2026-12-06); fewer than 12 per GPU is not measured on B300 yet.
- `score.sh <config> --steps 5000,...`: one prediction job per checkpoint and a scoring job after it. The run's
  data config picks the task. Without `BOARD` the records go to mia-evals' leaderboard, with the scored copies
  its views show; `BOARD=<folder>` sends them to a board outside it. `--score-only` scores predictions that
  exist. `--task <task>` scores a run's predictions on another task's test crops (only with `BOARD`).
  `PREDICT_PARTS=<n>` predicts each checkpoint with n jobs; `predict_part.py` gives each job its share of the
  crops, balanced by tiles. A prediction job asks for 4 slots (`PREDICT_SLOTS`): it uses one core and peaks at
  141 GiB, and a slot brings 40 GiB.

Job logs, runs, predictions, the experiment's board (`eval/board/`) and probes are in
`/nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_cellmap/`.
