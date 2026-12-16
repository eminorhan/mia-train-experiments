# lmd_ssl_v3 encoders on CellMap organelle semantic segmentation (task version 2)

The experiment fine-tunes lmd_ssl_v3 encoders with `semantic_seg` on the fit volumes of mia-evals' task
`cellmap_organelle_semantic_v2` and scores them on its test crops (mean IoU over 48 classes). It follows
[`lmd_ssl_v2_cellmap`](../lmd_ssl_v2_cellmap/), which used version 1 of the task, and keeps what scored best
there (its arm `3b_simmim_lvd_native_dice`): each dataset's native voxel size and a cross-entropy + Dice loss.

Every fit volume and test crop of the task is shown on
[the crops page](https://fileglancer.int.janelia.org/files/dLLjve-fpPGXhnVi/nrs/scicompsoft/orhane/mia-evals/cellmap_organelle_semantic_v2/crops/crops.html)
(330 fit volumes and 45 test crops; it opens on the Janelia network).

**Status on 2026-12-14:** thirty-seven runs are fine-tuned and scored (see "Runs" and "Results"). Eight are on
mia-evals' leaderboard: five on `cellmap_organelle_semantic_v2` (`1a_base_250k`, `1a_base_25k`,
`1a_simmim_lvd_b32_100k`, `1a_simmim_lvd_b32_25k`, `1f_p384_250k_p384_labelgrid`; five checkpoints each),
`1a_base_250k_task_v1` on `cellmap_organelle_semantic_v1` (five), and the two few-shot runs on
`cellmap_organelle_semantic_fewshot_v1` (ten each). Every other run added from 2026-12-05 on is scored on the
experiment's own board on /nrs only: the ten further `1a_base` and `1a_simmim_lvd_b32` checkpoints, the eight
other lmd_ssl_v3 arms, the other runs that change the recipe (384^3 windows, the label grid, the Dice weight,
layer-wise learning-rate decay, the batch size), the released DINOv3 checkpoint, and three more seeds of
`1a_base_250k`. So are the scores of `1a_base_250k` on version 1's test crops: a run fine-tuned on version 2's
fit split is not an entry of version 1. `1f_p384_250k_p384_labelgrid` is on both boards, with the same scores.

**The main finding so far:** four seeds of `1a_base_250k` have best checkpoints from 0.4945 to 0.5178 (standard
deviation 0.011). Every other run's best checkpoint is inside the range where one more run of `1a_base_250k`
would fall with 95% probability (0.464 to 0.542), so the 48-class score of single runs separates none of the
encoders and recipes tried here from it. Half of the 48 classes occur in 10 or fewer of the 45 test crops, and
those classes carry the spread (see "Run-to-run variability" and "Rare and common classes").

All ten pretraining checkpoints of lmd_ssl_v3's `1a_base` (every 25k steps to 250k) and all four of lmd_ssl_v2's
`1a_simmim_lvd_b32` (to 100k) are fine-tuned on `cellmap_organelle_semantic_v2`. Of those fourteen runs, the
`1a_base` runs at 125k to 225k were fine-tuned on B300 nodes and the others on H200 nodes. The runs added from
2026-12-09 on were fine-tuned on B300 nodes, except `1a_base_250k_labelgrid` (an H200 node).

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

### Runs added from 2026-12-09 on

All are fine-tuned on `cellmap_organelle_semantic_v2` and scored on its 45 test crops, with `1a_base_250k`'s
recipe unless the table says otherwise. `1a_base_250k` is the run each is compared with.

| Config | Encoder | Differs from `1a_base_250k` in |
| --- | --- | --- |
| `1b_em_250k` | lmd_ssl_v3 `1b_em` (EM only), step 250k | the encoder |
| `1d_res_4to16nm_250k` | `1d_res_4to16nm` (pretraining resolution 4 to 16 nm), step 250k | the encoder |
| `1e_native_250k` | `1e_native` (native voxel sizes), step 250k | the encoder |
| `1g_data10pct_250k` | `1g_data10pct` (10% of the data), step 250k | the encoder |
| `1i_swe02_250k`, `1j_swe08_250k` | `1i_swe02`, `1j_swe08` (size weighting 0.2 and 0.8), step 250k | the encoder |
| `1k_vithplus_250k` | `1k_vithplus` (ViT-H+), step 250k | the encoder and its size: width 1280, 32 blocks, 20 heads, SwiGLU; the head reads blocks 10, 20 and 31 |
| `1l_mae_250k` | `1l_mae` (MAE, plain ViT-L), step 250k | the encoder and its model class (`vit3d`) |
| `1f_p384_250k_p384` | `1f_p384` (SimMIM on 384^3 crops), step 250k | the encoder; 384^3 training and prediction windows |
| `1a_base_250k_labelgrid` | `1a_base`, step 250k | every crop is read at its label array's voxel size |
| `1f_p384_250k_p384_labelgrid` | `1f_p384`, step 250k | both: 384^3 windows on the label grid |
| `1a_base_250k_dice4`, `1a_base_250k_dice9` | `1a_base`, step 250k | the Dice term weighted 4 and 9 instead of 1 |
| `1a_base_250k_lld075` | `1a_base`, step 250k | layer-wise learning-rate decay 0.75: the head trains at 3e-4, the last encoder block at 0.75 of that, the first at 0.75^24 of it |
| `dinov3_lvd` | the released DINOv3 ViT-L (LVD-1689M, natural images), its 2D weights inflated to 3D | the encoder: no pretraining on microscopy |
| `1a_base_250k_b16`, `1a_base_250k_b32` | `1a_base`, step 250k | 2 and 4 windows per GPU (global batch 16 and 32); 10k steps, warmup 1k, a checkpoint every 1k |
| `1a_base_250k_seed1`, `_seed2`, `_seed3` | `1a_base`, step 250k | the random seed: 1, 2 and 3 instead of 0 |

- **The arms** are lmd_ssl_v3's (its README defines them). Not fine-tuned: `1c` (ExM only), `1f` at 256^3, `1h`
  and `1m` (their pretraining ended on 2026-12-13), `1n` and `1o` (not started), `1p` (stopped at 25k steps).
- **Seeds.** The seed sets the head's initial weights, the windows drawn and the augmentations. Every run except
  the three seed runs uses seed 0.
- **`dinov3_lvd`** is the checkpoint `1a_base`'s pretraining started from. It shows what the pretraining on
  microscopy adds on this task.
- **Batch size.** On a B300 GPU (268 GiB) 2 windows take 119 to 128 GiB and 4 take 234 to 251 GiB, so 32 is the
  largest global batch on one node. The learning rate is the same at every batch size. `1a_base_250k_b4` (one
  window on each of 4 GPUs) was stopped at step 2,000 and has no checkpoint.
- **`1l_mae_250k`** runs on mia-train d414a95, the first commit whose plain ViT feeds the UNETR head; training
  and prediction both (`MIA_TRAIN=<pinned copy>`). The loss, the heads and `predict.py` are the same in a1812c2.
- **384^3 windows** cost 7.1 s per step on a B300 node, 49 h for a run, against 4.8 h at 256^3. The start-up
  operation count does not fit in memory at that size (`measure_mfu = false`).
- **The label grid.** In 39 of the 45 test crops and 201 of the 328 fit volumes the labels are 2x2x2 finer than
  the raw. Every other run trains on the label level at the raw voxel size and predicts one class per raw voxel;
  mia-evals then gives each label voxel the class of the raw voxel that holds its center. A label-grid run asks
  for each such crop at its label voxel size, so the raw is upsampled 2x and the model trains and predicts on the
  grid the labels are painted on. A window then spans half the distance along each axis.
- **Dice weight.** The loss is cross-entropy + `dice_weight` x Dice. Cross-entropy counts voxels; Dice counts
  every class present in a batch equally. The two runs ask whether more class balance helps the small and thin
  classes.
- **Scoring.** From 2026-12-10 on each checkpoint is predicted as soon as it is saved: a gate job waits for the
  checkpoint (`jobs/eval/gate_checkpoint_glob.sh`), and the prediction jobs wait for the gate. On the label grid
  a checkpoint needs 5,575 tiles of 256^3 (1,704 on the raw grid) or 2,836 of 384^3, and a prediction job up to
  382 GiB of host memory at 256^3; at 384^3 three crops need 493 to 731 GiB, so every crop has its own job and
  those three get 24 slots on 2 GPUs (`PREDICT_PARTS=45`, `PREDICT_BIG_PARTS`). The launch scripts are in
  `jobs/launch_*.sh` on /nrs.

## Results

Mean IoU over the 48 classes, pooled over the test crops. One run per config; only `1a_base_250k` has more than
one seed (see "Run-to-run variability").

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
  These ten runs all use seed 0. Four seeds of `1a_base_250k` vary more at their best checkpoint (standard
  deviation 0.0109, see "Run-to-run variability") than the ten do (0.0080).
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
against the encoder's pretraining steps). `probes/v2_all_runs_20261212/` holds the plots of the 25k-step runs
whose encoder is at its last checkpoint: `v2_all_runs.png` (the five checkpoints of each run),
`v2_best_checkpoint.png` (each run's best checkpoint, with the four seeds' mean ± 1 standard deviation as a band)
and `v2_best_checkpoint_common*.png` (the same on subsets of the classes, see "Rare and common classes").
`probes/v2_batch_runs_20261212/v2_batch_runs.png` shows the two batch-size runs against the best checkpoints of
the four batch-8 seeds (mean ± 1 standard deviation, and the highest of the four).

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

### The other lmd_ssl_v3 arms

On version 2's 45 test crops, each arm at pretraining step 250k (scored 2026-12-10 to 2026-12-12). One run each.

| Fine-tune step | `1a_base` | `1b_em` | `1d_res_4to16nm` | `1e_native` | `1g_data10pct` | `1i_swe02` | `1j_swe08` | `1k_vithplus` | `1l_mae` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5k | 0.4014 | 0.3933 | 0.4085 | 0.4049 | 0.3985 | 0.4106 | 0.4010 | 0.4715 | 0.3634 |
| 10k | 0.5178 | 0.5027 | 0.5056 | 0.4949 | 0.5002 | 0.5127 | 0.4773 | 0.5113 | 0.4725 |
| 15k | 0.4969 | 0.5003 | 0.5054 | 0.4973 | 0.4929 | 0.4865 | 0.4945 | 0.4846 | 0.1401 |
| 20k | 0.4815 | 0.4642 | 0.4629 | 0.4793 | 0.4413 | 0.4679 | 0.4603 | 0.4608 | 0.4585 |
| 25k | 0.4304 | 0.3871 | 0.4310 | 0.4396 | 0.3882 | 0.4383 | 0.4285 | 0.4122 | 0.4398 |
| best | 0.5178 | 0.5027 | 0.5056 | 0.4973 | 0.5002 | 0.5127 | 0.4945 | 0.5113 | 0.4725 |
| mean, 10k to 25k | 0.4816 | 0.4636 | 0.4762 | 0.4778 | 0.4557 | 0.4764 | 0.4651 | 0.4673 | 0.3778 |

- **No arm beats `1a_base`'s best checkpoint.** The seven other SimMIM arms peak between 0.4945 and 0.5127. The
  ten `1a_base` runs above peak between 0.5002 and 0.5205: four of the seven arms are inside that spread of one
  pretraining run, `1g_data10pct` is at its lower edge, and `1e_native` and `1j_swe08` are 0.003 and 0.006 below
  it. These single runs do not separate the arms: all eight peak inside the range of one run of `1a_base_250k`
  (0.464 to 0.542, see "Run-to-run variability").
- **`1k_vithplus`** is far ahead at 5k (+0.070) and below `1a_base` from 10k on.
- **`1l_mae`** peaks at 0.4725, 0.045 below `1a_base` and below the best of every `1a_base` run above. It
  differs in two ways at once, a plain ViT and MAE pretraining, and was fine-tuned with a recipe tuned for the
  other model.
- **`1l_mae` at 15k is one bad checkpoint.** The batch logged at step 15000 had cross-entropy 1.01 and gradient
  norm 6.4 (0.24 and 0.55 at step 14000). The checkpoint saved there calls 62% of the scored test voxels cytosol
  (42% at 10k). The run was back to normal at step 16000 and scores 0.4585 at 20k. `1a_base_250k_dice9` shows
  the same spike in its log at the same step (cross-entropy 1.76, gradient norm 21) without damage to its
  checkpoint; five other runs are normal on that batch. The cause is not known.

### Window size and label grid

| Fine-tune step | `1a_base_250k` | `1f_p384_250k_p384` | `1a_base_250k_labelgrid` | `1f_p384_250k_p384_labelgrid` |
| --- | --- | --- | --- | --- |
| 5k | 0.4014 | 0.4504 | 0.4125 | 0.4476 |
| 10k | 0.5178 | 0.5004 | 0.5000 | 0.5308 |
| 15k | 0.4969 | 0.4381 | 0.4910 | 0.5181 |
| 20k | 0.4815 | 0.4236 | 0.4855 | 0.5163 |
| 25k | 0.4304 | 0.4009 | 0.4882 | 0.5154 |
| best | 0.5178 | 0.5004 | 0.5000 | 0.5308 |
| mean, 10k to 25k | 0.4816 | 0.4408 | 0.4912 | 0.5201 |

- **384^3 windows** (`1f_p384_250k_p384`): ahead at 5k (+0.049), 0.017 below at its best checkpoint, and it
  declines faster after 10k. The encoder differs too, so this is not window size alone.
- **The label grid** (`1a_base_250k_labelgrid`): 0.018 below at its best checkpoint, but it holds about 0.49 from
  10k to 25k where `1a_base_250k` falls to 0.43.
- **Membranes gain late.** The 13 membrane-like classes (`pm` and every `_mem` class) average 0.344, 0.351,
  0.340 and 0.345 at 10k to 25k on the label grid, against 0.353, 0.321, 0.306 and 0.266; 5, 11, 12 and 13 of
  the 13 are higher.
- **Nuclear pores are lost at 10k.** `np`, `np_in` and `np_out` score 0 there on the label grid (0.391, 0.299
  and 0.220 on the raw grid); at 25k `np` is 0.083 against 0.397.
- **Both together** (`1f_p384_250k_p384_labelgrid`): the highest score of the experiment, 0.5308 at 10k, and it
  holds 0.515 to 0.518 from 15k to 25k. At every step from 10k on it is above all four seeds of `1a_base_250k`
  (their highest: 0.5178, 0.5047, 0.4883, 0.4557). Its best checkpoint is 0.028 above the seeds' mean, about two
  and a half standard deviations, which one run does not resolve (see "Run-to-run variability"). Compared with
  `1f_p384_250k_p384` only the grid differs; compared with `1a_base_250k_labelgrid` the encoder differs as well.
- **Neither label-grid run declines late.** At 25k the four seeds of `1a_base_250k` average 0.4257 (standard
  deviation 0.0233). The 384^3 label-grid run is 0.090 above that, outside the range of one run at that step
  (0.343 to 0.509); the 256^3 one is 0.063 above, inside it. The step was picked after seeing the scores.
- **Six rare classes separate the two label-grid runs.** At 10k, on the 42 classes other than nuclear pores
  (`np`, `np_in`, `np_out`) and ER exit sites (`eres`, `eres_lum`, `eres_mem`), both label-grid runs score 0.56
  (0.559 and 0.560), above `1a_base_250k` (0.547) and `1f_p384_250k_p384` (0.542). The three pore classes and
  the three exit-site classes average 0.000 and 0.175 in the 256^3 label-grid run, 0.337 and 0.312 in the 384^3
  one, and 0.303 and 0.325 in `1a_base_250k`. The six classes were picked after seeing the scores.
- **The pores are found but over-called.** From 15k on the 256^3 label-grid run finds 47 to 59% of the pore
  interior (`np_in`; `1a_base_250k`: 52% at 10k, 40% at 25k) but predicts it on 9 to 12 million voxels, 3% of
  them correct; 69 to 74% of the false ones are cytosol.
- **A window holds less tissue on the label grid.** A window covers on average 95% of a fit crop with finer
  labels on the raw grid at 256^3, 32% on the label grid at 256^3 and 81% on the label grid at 384^3. Whether
  that is why the 256^3 label-grid run loses the pores is not measured.
- Pixel accuracy on the test crops at 10k is 0.900 to 0.902 in all four runs.

### How much the raw grid can cost

`probes/coarse_label_bound_20261212/` on /nrs computes, from the test labels alone and with the scorer's own
grid and class table, the best score a prediction with one class per raw voxel can reach (`bound.md`).

| | Mean IoU | 13 membrane-like classes | The other 35 |
| --- | --- | --- | --- |
| `1a_base_250k` at 10k | 0.5178 | 0.353 | 0.579 |
| Each raw voxel takes its most common label | 0.9027 | 0.830 | 0.930 |
| That labelling tuned for mean IoU | 0.9035 | 0.831 | 0.931 |
| Ceiling: each class at its own optimum | 0.9042 | 0.831 | 0.931 |

- **A raw-grid prediction can score at most 0.904**, between the tuned labelling (which exists) and the ceiling
  (which nothing can exceed). The raw grid costs at most 0.096 of `1a_base_250k`'s shortfall of 0.482.
- **No class is capped below 0.79.** The lowest ceilings are `perox_mem` 0.794, `ld_mem` 0.805, `golgi_mem` and
  `mt_out` 0.807; the model scores 0.18 to 0.37 on those four.
- 6.6% of the scored label voxels lie in raw voxels that hold more than one class.
- The stored label level at the raw voxel size is the most common label of each raw voxel (it differs on
  26,936 of 2.97 billion scored voxels), so a model that fitted its training labels perfectly would score 0.903.
  Six test crops with finer labels store no such level (`jrc_hela-2` 9 and 14, `jrc_mus-kidney` 159, 161 and
  558, `jrc_mus-liver` 139).
- The check built into the probe: the same code scores `1a_base_250k`'s real predictions and reproduces its
  record, per crop and per class.

### Dice weight

| Fine-tune step | `1a_base_250k` (Dice 1) | `1a_base_250k_dice4` | `1a_base_250k_dice9` |
| --- | --- | --- | --- |
| 5k | 0.4014 | 0.4239 | 0.4479 |
| 10k | 0.5178 | 0.5038 | 0.5169 |
| 15k | 0.4969 | 0.4939 | 0.5083 |
| 20k | 0.4815 | 0.4481 | 0.5076 |
| 25k | 0.4304 | 0.4106 | 0.4607 |
| best | 0.5178 | 0.5038 | 0.5169 |
| mean, 10k to 25k | 0.4816 | 0.4641 | 0.4984 |

The question was whether the small and thin classes score low because the loss gives them too little weight.
Said before the runs: the idea holds if those classes gain through fewer misses, and fails if false alarms rise
and the membranes do not move.

- **The peak does not rise** (0.5178, 0.5038, 0.5169, all at 10k). A stronger Dice term speeds up the start: at
  5k the score rises with the weight.
- **Misses turn into false alarms.** Over the 11 single-id membrane classes at 10k, misses fall from 0.305 of a
  class's union to 0.252 and 0.274, false alarms rise from 0.354 to 0.416 and 0.386, and the IoU stays (0.341,
  0.331, 0.340). Misses are lower in 8 and 9 of the 11 classes, false alarms higher in 8 and 8.
- **The small classes named beforehand do not gain.** `ves_mem` rises (0.191 to 0.241 and 0.221); `eres_mem`
  and `endo_mem` fall; `echrom` is never predicted in any of the three runs.
- **Late checkpoints.** The 9:1 run is above `1a_base_250k` at 15k to 25k (+0.011, +0.026, +0.030), the 4:1 run
  below (-0.003, -0.033, -0.020). Opposite signs for two weights on the same side of 1 read as run-to-run noise.
- Reading: too little loss weight is not the main cause of the thin-structure errors. Only the Dice weight was
  changed; per-class cross-entropy weights cannot be combined with the label sets this recipe uses.

### Layer-wise learning-rate decay

| Fine-tune step | `1a_base_250k` | `1a_base_250k_lld075` |
| --- | --- | --- |
| 5k | 0.4014 | 0.4206 |
| 10k | 0.5178 | 0.5061 |
| 15k | 0.4969 | 0.4504 |
| 20k | 0.4815 | 0.4465 |
| 25k | 0.4304 | 0.4287 |
| best | 0.5178 | 0.5061 |
| mean, 10k to 25k | 0.4816 | 0.4579 |

Every other run trains every encoder block at the full learning rate. The question was whether that overwrites
the pretrained encoder, which would explain why the arms score alike and why the score declines after 10k. Said
before the run: the idea holds if the best checkpoint reaches about 0.54 or the score stays flat after 10k, and
fails if the best checkpoint is inside the 0.50 to 0.52 of the `1a_base` runs.

- **It fails on both counts.** The best checkpoint is 0.5061, and the score falls by 0.056 from 10k to 15k
  (`1a_base_250k`: 0.021).
- Only the value 0.75 was tried.

### The released DINOv3 checkpoint

| Fine-tune step | `1a_base_250k`, mean of four seeds | `dinov3_lvd` |
| --- | --- | --- |
| 5k | 0.4017 | 0.2963 |
| 10k | 0.4916 | 0.4211 |
| 15k | 0.4915 | 0.4721 |
| 20k | 0.4696 | 0.4386 |
| 25k | 0.4257 | 0.3959 |
| best | 0.5030 | 0.4721 |

The "best" row holds the mean of the four seeds' best checkpoints. Said before the run: a best checkpoint inside
0.50 to 0.52 would mean that the pretraining on microscopy adds nothing on this task with this recipe, and one
at or below about 0.45 that it does.

- **The result is between the two:** 0.4721, 0.031 below the seeds' mean. That is 2.8 of the seeds' standard
  deviations, inside the range of one run of `1a_base_250k` (see "Run-to-run variability").
- **The pretraining speeds up the start:** +0.105 at 5k and +0.070 at 10k.
- **On the 24 common classes the gap is clear:** 0.4827 against 0.5095 with a seed standard deviation of 0.0025
  (see "Rare and common classes").

### Batch size

| Fine-tune step | `1a_base_250k_b16` | `1a_base_250k_b32` |
| --- | --- | --- |
| 1k | 0.1826 | 0.2248 |
| 2k | 0.3818 | 0.3808 |
| 3k | 0.4284 | 0.4564 |
| 4k | 0.4520 | 0.4982 |
| 5k | 0.4802 | 0.4973 |
| 6k | 0.4977 | 0.5168 |
| 7k | 0.4954 | 0.4712 |
| 8k | 0.4729 | 0.4275 |
| 9k | 0.4755 | 0.4286 |
| 10k | 0.4567 | 0.4196 |
| best | 0.4977 | 0.5168 |

- **No trend with batch size.** The best checkpoints are 0.4977 (batch 16) and 0.5168 (batch 32), both at 6k;
  the four batch-8 seeds have 0.5030 ± 0.0109. The two runs' best is taken over ten checkpoints, a batch-8 run's
  over five.
- **Batch 32's best is a single checkpoint:** 0.4973 at 5k, 0.5168 at 6k, 0.4712 at 7k.
- **Both decline after 6k to 7k**, as the batch-8 runs do after 10k to 15k. The schedule differs too (10k steps,
  warmup 1k), so these runs do not isolate the batch size.

### Run-to-run variability

Four runs of `1a_base_250k` that differ only in the seed:

| Fine-tune step | seed 0 (`1a_base_250k`) | seed 1 | seed 2 | seed 3 | mean | standard deviation |
| --- | --- | --- | --- | --- | --- | --- |
| 5k | 0.4014 | 0.3791 | 0.4309 | 0.3952 | 0.4017 | 0.0216 |
| 10k | 0.5178 | 0.4500 | 0.4945 | 0.5041 | 0.4916 | 0.0293 |
| 15k | 0.4969 | 0.4952 | 0.4694 | 0.5047 | 0.4915 | 0.0153 |
| 20k | 0.4815 | 0.4883 | 0.4443 | 0.4641 | 0.4696 | 0.0197 |
| 25k | 0.4304 | 0.4557 | 0.4010 | 0.4157 | 0.4257 | 0.0233 |
| best | 0.5178 | 0.4952 | 0.4945 | 0.5047 | 0.5030 | 0.0109 |

- **Best checkpoint: 0.5030 ± 0.0109** (mean and standard deviation). It is the 10k checkpoint for seeds 0 and 2
  and the 15k one for seeds 1 and 3. At a fixed step the standard deviation is 0.015 to 0.029.
- **What one run resolves.** One more run of the same config would fall within the mean ± 3.56 standard
  deviations with 95% probability: 0.464 to 0.542. The factor comes from the t distribution with 3 degrees of
  freedom and includes the uncertainty of a mean and a standard deviation estimated from four runs.
- **Every run of this experiment on this task has its best checkpoint inside that range**, from 0.4721
  (`dinov3_lvd`) to 0.5308 (`1f_p384_250k_p384_labelgrid`). The 48-class score of a single run separates none of
  the encoders and recipes tried here from `1a_base_250k`.
- Seed 0, which every other run uses, gave the highest of the four best checkpoints.

### Rare and common classes

The 48 classes split in half by the number of test crops that contain them:

- **24 common classes**, each in 14 or more of the 45 test crops: `cell`, `cyto`, `ecs`, `pm`, and the
  endosome, ER, lysosome, mitochondrion, microtubule and vesicle classes.
- **24 rare classes**, each in 10 or fewer: the Golgi, lipid-droplet and peroxisome classes (5 crops), the
  ER-exit-site classes and `echrom` (7), the nuclear-pore classes and `hchrom` (8), `chrom` and `nucpl` (9), the
  nuclear-envelope classes and `nuc` (10).

Best checkpoint of the four seeds, with the mean IoU taken over a subset of the classes (the best checkpoint is
chosen on that subset's score):

| Classes | seed 0 | seed 1 | seed 2 | seed 3 | standard deviation |
| --- | --- | --- | --- | --- | --- |
| all 48 | 0.5178 | 0.4952 | 0.4945 | 0.5047 | 0.0109 |
| the 24 common | 0.5125 | 0.5064 | 0.5098 | 0.5094 | 0.0025 |
| the 24 rare | 0.5230 | 0.4893 | 0.4792 | 0.5031 | 0.0190 |
| the 24 with the most test voxels | 0.6947 | 0.6685 | 0.6799 | 0.6675 | 0.0127 |

- **The seeds agree on the common classes** and disagree on the rare ones: 0.0025 against 0.0190.
- **Crops count, not voxels.** The 24 largest classes include large ones found in few crops (`nuc`, `chrom`,
  `golgi`, `ld`, `ne`) and leave out small ones found in many (`ves`, `lyso`, `mt`, `mito_ribo`). On that subset
  the seeds disagree as much as on all 48.
- **The nuclear envelope brings the spread back.** With the classes added in order of crop count (ties by
  voxels), the standard deviation is 0.0040 for 25 classes (`nuc` added), 0.0086 for 26 (`ne`), 0.0120 for 28,
  0.0153 for 30 and 0.0137 for 36.

Each run's best checkpoint on all 48 classes and on the 24 common ones (chosen on each score separately), for
the 25k-step runs whose encoder is at its last checkpoint:

| Run | All 48 classes | The 24 common classes |
| --- | --- | --- |
| `1a_base_250k`, four seeds | 0.5030 ± 0.0109 | 0.5095 ± 0.0025 |
| `1f_p384_250k_p384_labelgrid` | 0.5308 | 0.5286 |
| `1a_base_250k_labelgrid` | 0.5000 | 0.5243 |
| `1g_data10pct_250k` | 0.5002 | 0.5217 |
| `1b_em_250k` | 0.5027 | 0.5207 |
| `1a_base_250k_dice9` | 0.5169 | 0.5191 |
| `1d_res_4to16nm_250k` | 0.5056 | 0.5178 |
| `1e_native_250k` | 0.4973 | 0.5126 |
| `1a_base_250k_dice4` | 0.5038 | 0.5126 |
| `1k_vithplus_250k` | 0.5113 | 0.5125 |
| `1a_simmim_lvd_b32_100k` | 0.4878 | 0.5089 |
| `1f_p384_250k_p384` | 0.5004 | 0.5083 |
| `1i_swe02_250k` | 0.5127 | 0.5054 |
| `1a_base_250k_lld075` | 0.5061 | 0.4988 |
| `1j_swe08_250k` | 0.4945 | 0.4949 |
| `1l_mae_250k` | 0.4725 | 0.4890 |
| `dinov3_lvd` | 0.4721 | 0.4827 |

- **On the common classes single runs begin to separate.** One more run of `1a_base_250k` would fall within
  0.5006 to 0.5184 with 95% probability. Nine of the sixteen other runs are outside: the two label-grid runs,
  `1g_data10pct_250k`, `1b_em_250k` and `1a_base_250k_dice9` above, `1a_base_250k_lld075`, `1j_swe08_250k`,
  `1l_mae_250k` and `dinov3_lvd` below.
- **Only `dinov3_lvd` remains after a correction for the sixteen comparisons** (p about 0.002 against a
  threshold of 0.003).
- Caveats: the split into common and rare was chosen after seeing the seeds' scores, there are four seeds, and
  seed 0 is again the highest of the four.
- **The fit split is short of the same classes.** The rare classes are in 15 (`golgi`) to 39 (`chrom`) of the
  328 fit volumes, and `nuc` is in 87. Among the 184 fully annotated fit crops they are about as frequent as in
  the test split (Golgi 8% against 11%, nuclear pores 17% against 18%, nuclear envelope 18% against 22%).
- **A larger test split holds more crops per class.** The 193 test crops of
  `cellmap_organelle_semantic_fewshot_v1` hold each rare class in 13 to 33 crops.

### Where `1a_base_250k` loses its score

`probes/error_analysis_20261210/` on /nrs splits the shortfall of `1a_base_250k` at 10k (1 - 0.5178) exactly, by
confusion-matrix cell (`confusion_*.md`; the same report exists for the Dice runs).

- The 15 costliest classes carry 49% of the shortfall; each holds under 0.6% of the scored voxels (`echrom`,
  the microtubule, vesicle, nuclear-pore and ER-exit-site classes, and the membranes of small organelles).
- By kind of error: the right organelle but the wrong part (membrane against lumen) 27%, an organelle called
  cytosol 17%, cytosol called an organelle 17%, vesicular organelles confused with each other 12%, the wrong
  compartment inside the nucleus 11%. With the first kind fixed the mean IoU would be 0.625.
- Class size and IoU go together (rank correlation 0.80 over the 31 single-id classes), but at equal size the
  membrane classes score far lower: `er_mem` has 122 M test voxels and scores 0.414, `perox_lum` has 6.6 M and
  scores 0.701.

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
- `data_configs/train_native_p384.yaml`, `predict_native_p384.yaml`: the same volumes with 384^3 windows
  (`env WINDOW=384 bash make_data_configs.sh`); a prediction box is the crop plus 192 voxels each side.
- `data_configs/train_native_labelgrid.yaml`, `predict_native_labelgrid.yaml`: the same volumes with every crop
  whose labels are finer than its raw read at the label voxel size (`env LABEL_GRID=1 bash
  make_data_configs.sh`): 201 of the 328 fit volumes and 39 of the 45 test crops, all 2x2x2. The files ending in
  `_p384_labelgrid` combine the two (`env WINDOW=384 LABEL_GRID=1`).
- `<config>.toml`: one run each.
- `submit.sh <config>`: a 20-step smoke run, then the run on one node (`QUEUE=gpu_h200` for an H200 node; the
  default is `gpu_b300`). The run reads copies of its configs, frozen at its first submission. It asks for 1 slot
  per GPU on H200 nodes and 2 on B300 nodes (`SLOTS_PER_GPU`). On H200 a run keeps its 96-slot pace at 8 slots
  (measured 2026-12-06); fewer than 12 per GPU is not measured on B300 yet. `--no-smoke` skips the smoke run, and
  `HOSTS=<node>` keeps the jobs on that node.
- `score.sh <config> --steps 5000,...`: one prediction job per checkpoint and a scoring job after it. The run's
  data config picks the task. Without `BOARD` the records go to mia-evals' leaderboard, with the scored copies
  its views show; `BOARD=<folder>` sends them to a board outside it. `--score-only` scores predictions that
  exist. `--task <task>` scores a run's predictions on another task's test crops (only with `BOARD`).
  `PREDICT_PARTS=<n>` predicts each checkpoint with n jobs; `predict_part.py` gives each job its share of the
  crops, balanced by tiles. A prediction job asks for 4 slots (`PREDICT_SLOTS`): it uses one core and peaks at
  141 GiB, and a slot brings 40 GiB. `PREDICT_BIG_PARTS="5 6"` gives those parts 24 slots on 2 GPUs (960 GiB): a
  queue allows 12 slots per GPU. `predict_part.py` counts tiles on the raw grid, so on the label grid its shares
  are unequal (1.5 h to 9 h per job at 256^3); `PREDICT_PARTS=45` gives every test crop its own job instead.

Job logs, runs, predictions, the experiment's board (`eval/board/`) and probes are in
`/nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_cellmap/`.
