# MuViT2 encoder pretrained on the `lmd_ssl_v3` corpus and fine-tuned on CellMap v2

A worked example of mia-train's `muvit2` model, start to finish: pretrain it with masked autoencoding on the
[`lmd_ssl_v3`](../lmd_ssl_v3/) corpus, fine-tune it on the fit volumes of mia-evals' task
`cellmap_organelle_semantic_v2`, predict the task's test crops, and score them. The encoder has the size and
schedule of lmd_ssl_v3's arm `1l` (a plain ViT-L pretrained with MAE), so the two can be compared.

**Status on 2026-12-13:** the configs and scripts are written and tested at smoke size, on one GPU and on a full
B300 node (see "Smoke test"). No production run has started.

## MuViT2

muvit2 is a multi-resolution encoder from the Weigert lab. A sample is several windows of the same number of voxels
around one point, each at its own voxel size. Here there are two, the second 4 times as coarse as the first. In
pretraining:

| Level | Voxel size | Window | Width | Tokens at patch 8 |
| --- | --- | --- | --- | --- |
| fine | 8 nm | 64^3 voxels | 512 nm | 512 |
| coarse | 32 nm | 64^3 voxels | 2,048 nm | 512 |

- All 1,024 tokens attend to each other. A token is placed by its position, so tokens of the two levels that lie
  at the same place share a position, and a scale embedding tells the levels apart.
- The coarse window covers the cube that a 256^3 window at 8 nm covers, which is arm `1l`'s input. muvit2 sees it
  at a quarter of the resolution, plus its central 512 nm at full resolution, in 1,024 tokens instead of 32,768.
- A segmentation head predicts for the fine window only. The coarse level is context.

Fine-tuning and prediction read every volume at its own voxel size and 4 times that, as lmd_ssl_v3_cellmap reads
every volume at its own voxel size. In a 2 nm volume the two levels are 2 nm and 8 nm.

The model's `voxel_sizes` stay `[[8, 8, 8], [32, 32, 32]]` throughout. The model is not told a volume's voxel
size, as a plain ViT is not. What it needs from the data config:

- two levels, the second 4 times as coarse as the first, finest first (`resolutions`). mia-train checks the
  number of levels; it cannot check their ratio.
- the model's `spatial_axes` (`"xyz"`) matching the data config's `output_axes` (`lcxyz`). mia-train checks this.

## End-to-end example

Run each from the repository's root. Every script is a short job script with its command written out; the `bsub`
line is also in the script's header.

**1. Pretrain** (`pretrain.toml`; one B300 node; about 12 hours, see "Speed" below):

```bash
bsub -P miaai -q gpu_b300 -gpu "num=8" -n 96 -W 48:00 -r -J lmd3mv2_pretrain \
     -o /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2/jobs/pretrain_%J.log \
     bash lmd_ssl_v3_muvit2/pretrain.sh
```

**2. Fine-tune** (`finetune.toml`; one B300 node; about 2 hours). First put the pretraining run's directory
into `finetune.toml`, at `[init] path`:

```bash
bsub -P miaai -q gpu_b300 -gpu "num=8" -n 96 -W 24:00 -r -J lmd3mv2_finetune \
     -o /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2/jobs/finetune_%J.log \
     bash lmd_ssl_v3_muvit2/finetune.sh
```

**3. Predict** the 45 test crops with one checkpoint (one GPU; about an hour and a half). The arguments are the
fine-tuning run's directory and the step:

```bash
bsub -P miaai -q gpu_h200 -gpu "num=1" -n 4 -W 4:00 -J lmd3mv2_predict \
     -o /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2/jobs/predict_%J.log \
     bash lmd_ssl_v3_muvit2/predict.sh \
     /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2/runs/lmd3mv2__finetune_<date>_<time> 25000
```

**4. Score** that checkpoint (a CPU job), with the same two arguments:

```bash
bsub -P miaai -n 8 -W 1:00 -J lmd3mv2_score \
     -o /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2/jobs/score_%J.log \
     bash lmd_ssl_v3_muvit2/score.sh \
     /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2/runs/lmd3mv2__finetune_<date>_<time> 25000
```

The score is the task's: mean IoU over 48 classes, pooled over the test crops. The record goes to this
experiment's own board (`eval/board/` on /nrs), not to mia-evals' leaderboard.

## Pretraining (compared against arm `1l` of `lmd_ssl_v3`)

| | This experiment | lmd_ssl_v3 `1l` |
| --- | --- | --- |
| Encoder | `muvit2`, 1024 wide, 24 blocks, 8 heads of 128 | `vit3d`, the same size |
| Input | 64^3 at 8 nm and 64^3 at 32 nm | 256^3 at 8 nm |
| Tokens per crop | 1,024 | 32,768 |
| Field of view | 2,048 nm | 2,048 nm |
| Algorithm | `muvit2_mae` | `mae` |
| Masking | 75% of all tokens, single patches, split at random between the levels | 90%, in 32-voxel blocks |
| Decoder | 4 blocks, 512 wide, 4 heads; one for both levels | 4 blocks, 512 wide, 4 heads |
| Crops per step | 256 (32 per GPU) | 32 (4 per GPU) |
| Steps and schedule | 250k, learning rate 3e-4, warmup 5k | the same |
| Volumes | 367 of `1l`'s 420 entries (see "Entries left out") | 420 |
| Start | from scratch | from scratch |

**Masking.** `muvit2_mae` has two independent settings:

- `mask_granularity`: what is hidden. 1 hides single patches. A larger number hides blocks of that many patches
  per axis, as `mae` and `simmim` do.
- `level_split`: how the visible patches are shared between the levels. `"dirichlet"` is the Weigert lab's: every
  sample draws a weight per level and takes its visible patches in proportion, so one level is often mostly
  hidden and must be rebuilt from the other. `"equal"` hides the same share of every level.

This run uses the Weigert lab's masking strategy. `1l`'s masking does not carry over to a 64^3 window: a level is an
8 x 8 x 8 grid of patches, so only 8 blocks of 32 voxels, and hiding 90% of them would leave one.

## Speed
Please note that this run is not compute-bound, whereas `1l` and all other arms in `lmd_ssl_v3` were compute-bound. 
A crop here has 1024 tokens, `1l`'s has 32768, so the GPU spends about 80 times less on a crop. Measured on a B300 node:

| | This experiment | `1l` |
| --- | --- | --- |
| Crops per step | 256 (32 per GPU) | 32 (4 per GPU) |
| Step time | 0.16 to 0.18 s | 0.70 s |
| Crops per second a GPU reads | 180 to 200 | 6 |
| Waiting for data | under 1% of the time | 7% of the time |

So 250k steps take about 12 hours. Two things set that pace, and neither is the GPU, which is busy for 0.08 s
of each step (mia-train's profiler):

- **The training process itself.** Handing one step's work to the GPU (forward, backward, optimizer,
  augmentation, copies) takes the process about 0.16 s, twice as long as the GPU needs to do it. This is the
  limit as the run is configured.
- **Reading the data.** With 16 loader workers per GPU (`num_workers` in `pretrain.toml`) no training process
  waits for data, and the node reads 1,581 crops per second. With 8 or 11 workers one of them sometimes waits,
  and the node reads 1,423 or 1,359.

This run reads 180 to 200 crops per second per GPU where `1l` reads 6. That is why read speed matters here and
not in `1l`: a store that is slow to read costs `1l` little, and here it would set the pace. Two cuttlefish
volumes are left out of pretraining for it (see "Entries left out"), although `1l` reads them. 

## Fine-tuning on CellMap v2

The recipe is [`lmd_ssl_v3_cellmap`](../lmd_ssl_v3_cellmap/)'s (`1a_base_250k`): `semantic_seg` with the UNETR
head, cross-entropy + Dice 1:1, 25k steps, learning rate 3e-4, warmup 3k, a checkpoint every 5k steps.

The same as there:

- **Volumes.** All 328 fit volumes of that experiment's `train_native.yaml`, with its weights and windows. (The
  task has 330 fit entries; that config holds 328 of them.)
- **Voxel size.** Every volume is read at its own voxel size, 2 to 8 nm, and predicted at it.
- **Field of view.** The coarse window is 256 of the volume's voxels wide, as wide as that experiment's 256^3
  window: 512 nm in a 2 nm volume, 2,048 nm in an 8 nm volume.

Different:

- **Input.** Two 64^3 windows in place of one 256^3 window: the central 64 voxels at the volume's voxel size,
  and the whole field of view at 4 times that. A step holds 256 crops in place of 8.
- **Scales.** Pretraining saw 8 nm and 32 nm only. In the 119 fit volumes finer than 8 nm, fine-tuning shows the
  model finer scales. lmd_ssl_v3_cellmap's models have the same gap: they pretrain at 8 nm.

**Speed: fine-tuning does not wait for data.** Nothing is masked and the UNETR head works at full resolution,
so a step costs about four times the arithmetic of a pretraining step. On a full B300 node a step of 256 crops
takes 0.26 s (974 crops per second over 100 steps), and the ranks wait for data 0.2% of the time. At that rate
25k steps take about 2 hours. One H200 GPU needs the same 0.26 s for its 32 crops.

## The data configs

`make_data_configs.py` derives them from configs that other experiments already run on, so the volumes, boxes,
intensity windows and weights are unchanged. Run it as a job (`make_data_configs.sh`); it opens every store.

| File in `data_configs/` | From | Entries |
| --- | --- | --- |
| `pretrain_8nm_32nm_p64.yaml` | lmd_ssl_v3 `1l`'s pretraining config | 367 of 420 |
| `cellmap_fit_native_p64.yaml` | lmd_ssl_v3_cellmap's `train_native.yaml` | 328 of 328 |
| `cellmap_test_native_p64.yaml` | the task's `test.yaml` in mia-evals | 45 of 45 |

Pretraining reads every entry at 8 nm and 32 nm. The two CellMap configs give every volume its own two voxel
sizes (a `resolutions` line per volume): the one the source reads it at, and 4 times that.

## Entries left out

Fine-tuning and prediction leave nothing out: all 328 fit volumes and all 45 test crops of lmd_ssl_v3_cellmap's
configs are used. Pretraining leaves out 53 of `1l`'s 420 entries, about 5% of its draws. Every exclusion, with
its share of `1l`'s draws (the config's header lists them too):

| Entries | Share of the draws | Left out | Why |
| --- | --- | --- | --- |
| 2 cuttlefish volumes | 3.3% | on purpose, 2026-12-13 | Slow to read, in a run bound by its loader: they took 85% of the loader's time |
| 46 FlyEM mitochondria crops | 1.5% | on purpose, 2026-12-13 | A metadata error in their stores |
| 5 thin volumes | 0.1% | by miao | The 32 nm window does not fit |

The entries left out on purpose are named in `LEFT_OUT` in `make_data_configs.py`. To bring a dataset back,
delete its line there and rerun the script.

- **Cuttlefish volumes** (`em-cuttlefish-reiser-mpi-s-dec-5a/full`, `em-cuttlefish-reiser-mpi-s1a/full`): N5
  stores with 1024^3 gzip blocks. A crop takes 6.2 s to read; the median volume takes 0.02 s. `1l` reads them
  too, but its GPUs set its pace; here the loader does (see "Speed").
- **Mitochondria crops** (`em-drosophila-flyem-cns-mito-gt-v6`): their stores place the 8 nm level more than
  100 um from the coarser levels, so miao finds no place for both windows. Reported to LMD's maintainer on
  2026-12-13.
- **Thin volumes** (two Lucchi crops, `jrc-mus-nacc-2`, `aic-desmosome-3`, one kunduri22 crop): 0.8 to 2 um
  thick, too thin for the 32 nm window, which needs 2,080 nm.

## Prediction boxes

A test crop is predicted inside a box: the crop plus at least half a window on each side, and at least 66
coarse voxels per axis, because miao keeps the coarse window inside the box. All 45 crops are predicted with
64^3 windows, at the volume's own voxel size. A crop takes 512 to 2,744 tiles: the crops are about 800 nm wide,
so a crop of a 2 nm volume is 400 voxels wide and needs the most.

## Smoke test

Each step ran at smoke size on 2026-12-13, with the configs as they are now and mia-train 35f8e51. Scripts,
configs and logs are in `probes/fullnode/`, `probes/smoke/` and `probes/smoke_native/` on /nrs.

The two training steps, on a full B300 node (8 GPUs) with the commands of `pretrain.sh` and `finetune.sh` (job
156561943):

| Step | What ran | Result |
| --- | --- | --- |
| Pretrain | 300 steps of `pretrain.toml`, then the same command again up to 600 steps | `--resume` continued the run from its step-300 checkpoint. Training loss 0.062 at step 25, 0.015 at step 600. Validation loss 0.027 at step 150, 0.015 at step 600. 1,454 crops per second, 0.176 s per step. |
| Fine-tune | 100 steps of `finetune.toml` from the step-600 checkpoint | `[init]` copied all 299 encoder tensors. Loss 4.23 at step 10, 3.31 at step 100. 974 crops per second, 0.26 s per step. |

Prediction and scoring, on one H200 GPU (job 156561279), with a checkpoint from 60 fine-tuning steps on that
GPU:

| Step | What ran | Result |
| --- | --- | --- |
| Predict | `predict.sh`, the 45 test crops | All 45 crops at their own voxel size in 88 minutes: 38,823 tiles, 0.135 s per tile. |
| Score | `score.sh` | 94 s. Mean IoU 0.024: the model had 60 steps, so the number shows only that scoring runs. |

An earlier smoke, on 2026-12-11, ran all four steps end to end on one H200 GPU (jobs 156505823 and 156507273).
Fine-tuning and prediction then read every volume at 8 nm, a setup since replaced by the one above, and
pretraining still read the two cuttlefish volumes. Its scoring step ran through: mean IoU 0.024 for a model
with 60 fine-tuning steps, which shows only that scoring runs.

## Code

- mia-train 35f8e51, the commit that adds `muvit2_mae` (the scripts' `MIA_TRAIN`), as the read-only copy
  `/nrs/scicompsoft/orhane/probes/mia-train-pinned/35f8e51`. `muvit2` itself is in mia-train since 15db63a.
- miao 0.5.0, the read-only copy `miao-pinned/c53052d`.
- Scoring uses the mia-evals checkout.

## Files

- `pretrain.toml`, `finetune.toml`: the two runs.
- `pretrain.sh`, `finetune.sh`, `predict.sh`, `score.sh`: one job script per step.
- `make_data_configs.py`, `make_data_configs.sh`: write `data_configs/`. Edit the generator, not the configs.

Job logs, run directories, predictions, the board and probes are in
`/nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_muvit2/`.
