# lmd_ssl_v3 encoders on CellMap organelle semantic segmentation (task version 2)

The experiment fine-tunes lmd_ssl_v3 encoders with `semantic_seg` on the fit volumes of mia-evals' task
`cellmap_organelle_semantic_v2` and scores them on its test crops (mean IoU over 48 classes). It follows
[`lmd_ssl_v2_cellmap`](../lmd_ssl_v2_cellmap/), which used version 1 of the task, and keeps what scored best
there (its arm `3b_simmim_lvd_native_dice`): each dataset's native voxel size and a cross-entropy + Dice loss.

**Status on 2026-11-30:** the task and the data configs exist. No run is configured yet.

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

- **One task, one setting.** The regular task only, at native resolution, with cross-entropy + Dice.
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

Job logs and probes are in `/nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_cellmap/`.
