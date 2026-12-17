# lmd_ssl_v3 encoders on neuron instance segmentation (affinity fine-tuning)

The experiment fine-tunes lmd_ssl_v3 encoders to predict affinities (`affinity_seg`) on labeled EM and ExM
volumes, and scores the resulting neuron instance segmentations with mia-evals. It follows the affinity arms of
[`lmd_ssl_v2`](../lmd_ssl_v2/), with more fine-tuning data and a larger test set.

**Status on 2026-12-17:** eleven of the fourteen arms are submitted: six are running, the first since 2026-12-16,
and five wait for a free node. The three arms that need four nodes (`1f_p384`, `1k_vithplus`, `1m_mae_p384`) are
not submitted. The mia-evals tasks are defined: `lmd_neuron_instance_v3`, with `em_neuron_instance_v1` and
`exm_neuron_instance_v1` for its EM and its ExM volumes. The scoring scripts are not written, and no run is scored.

[The split page](https://fileglancer.int.janelia.org/files/dLLjve-fpPGXhnVi/nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/probes/split_page/splits.html)
shows every fine-tuning and test volume with a picture and a neuroglancer view (it opens on the Janelia
network).

## Data configs

The seven data configs are in [`data_configs/`](data_configs/). The base config holds all of the fine-tuning
data. Each of the other six changes one thing about it, as the data configs of [`lmd_ssl_v3`](../lmd_ssl_v3/)
do for the pretraining corpus. Bold marks the setting that a config changes.

| Config | Resolution | Input size | Modality | Size exponent | Entries | Share of an epoch, EM / ExM | Data config |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base config | 8 nm | 256³ | EM/ExM | 0.4 | 109 | 94.8% / 5.2% | [`8nm_p256_swe0.4_census20261216.yaml`](data_configs/8nm_p256_swe0.4_census20261216.yaml) |
| EM config | 8 nm | 256³ | **EM** | 0.4 | 96 | 100% / 0% | [`sel-em_8nm_p256_swe0.4_census20261216.yaml`](data_configs/sel-em_8nm_p256_swe0.4_census20261216.yaml) |
| ExM config | 8 nm | 256³ | **ExM** | 0.4 | 13 | 0% / 100% | [`sel-exm_8nm_p256_swe0.4_census20261216.yaml`](data_configs/sel-exm_8nm_p256_swe0.4_census20261216.yaml) |
| Resolution variability | **4-16 nm** | 256³ | EM/ExM | 0.4 | 108 | 94.7% / 5.3% | [`4to16nm_p256_swe0.4_up8_census20261216.yaml`](data_configs/4to16nm_p256_swe0.4_up8_census20261216.yaml) |
| Native resolution | **native** | 256³ | EM/ExM | 0.4 | 98 | 95.4% / 4.6% | [`native_p256_swe0.4_census20261216.yaml`](data_configs/native_p256_swe0.4_census20261216.yaml) |
| Larger inputs | 8 nm | **384³** | EM/ExM | 0.4 | 109 | 94.8% / 5.2% | [`8nm_p384_swe0.4_census20261216.yaml`](data_configs/8nm_p384_swe0.4_census20261216.yaml) |
| Size exp (0.2) | 8 nm | 256³ | EM/ExM | **0.2** | 109 | 89.3% / 10.7% | [`8nm_p256_swe0.2_census20261216.yaml`](data_configs/8nm_p256_swe0.2_census20261216.yaml) |

Terms:

- An *entry* is one labeled box that a config reads. A volume gives one entry or several: the optic lobe, the
  male CNS and ExPID82 are read in five boxes each.
- A *patch* is one training sample: 256³ voxels, or 384³ in the larger-inputs config.
- A *share of an epoch* is the probability that a patch comes from an entry or from a group of entries.

What each config holds:

- **Base config.** 96 EM entries and 13 ExM entries. The next section lists them by dataset.
- **EM config, ExM config.** The base config's EM entries and its ExM entries, unchanged.
- **Resolution variability.** Each patch is read at one isotropic voxel size, drawn log-uniformly from 4 to
  16 nm. 40 entries have a narrower range: the fine end stops at 8x upsampling of the stored voxels, and the
  coarse end stops where the entry's box no longer holds a patch. One zebra finch cube is left out
  (`zebrafinch_j0126_crop024`). It holds six objects, and a patch drawn from it over this range shows a
  median of three, under lmd-configs' floor of five.
- **Native resolution.** Every entry is read at its stored voxel size, so a patch is 256³ stored voxels: 8 nm
  for 52 entries, 9 x 9 x 20 nm for the 33 zebra finch cubes, 9.7 x 9.7 x 13 nm for ExPID82, 8 x 8 x 7.5 nm
  for fish2, 18 x 18 x 45 nm for PYR CA3 and 3.3 nm for Valentina iSIM. 11 entries are left out, because
  their box is thinner than 256 stored voxels along z: Kasthuri AC3, CREMI A and B, MICrONS, and seven of the
  13 ExM entries (LICONN dentate gyrus and cortex, the three FlyID49 boxes, PPS and lobeTm1).
- **Larger inputs.** 384³ patches at 8 nm. 26 entries whose box cannot hold such a patch at 8 nm are read on
  a finer grid: 20 at 6.4 nm (17 male CNS mito crops, Kasthuri AC3, MICrONS and LICONN cortex), three at
  5.12 nm (the FlyID49 boxes) and three at 4.096 nm (PPS, lobeTm1 and Valentina iSIM). The base config reads
  three entries on a finer grid for the same reason (PPS and Valentina iSIM at 6.4 nm, lobeTm1 at 5.12 nm).
- **Size exp (0.2).** A smaller exponent moves patches from the large entries to the small ones. The male CNS
  boxes fall from 27.4% of an epoch to 7.8%, and the optic lobe falls from 34.7% to 19.1%.

Where the configs come from:

- Six are copies of lmd-configs' configs in `configs/lmd_ssl_v3/labeled/finetune/`, which lmd-configs builds
  from the recipes of the same names in `recipes/lmd_ssl_v3/labeled/finetune/`. Each copy starts with a header
  that names its source.
- [`data_configs/make_native.py`](data_configs/make_native.py) derives the native config from the base config.
- [`make_data_configs.sh`](make_data_configs.sh) writes all seven. Run it as a cluster job, because it opens
  every store.

What a run needs to read them:

- **miao 0.6.0 or later.** The male CNS entries name a bucket address, which miao accepts since 0.6.0.
- **Bucket settings.** The five male CNS boxes are read from FlyEM's public bucket (`gs://flyem-male-cns`), so
  every patch from them is fetched over the network. In one process a 256³ patch from the bucket took a
  median of 0.84 s to read, against 0.15 s from disk. A run sets the retry budget and the stall timeout that
  [`mixed_local_cloud_data_reads`](../mixed_local_cloud_data_reads/) describes: `tensorstore_context` with
  680 retries in `[data]` and `[val_data]`, and `TENSORSTORE_CURL_LOW_SPEED_TIME_SECONDS=60` in the job.
- **`label_fill`.** A zebra finch cube's labels are smaller than a patch, so a patch reaches past them into
  the image around the cube. The cube entries carry `label_fill: -1`: the label voxels past the cube are -1,
  which the loss ignores.

## Fine-tuning and test data: lmd_ssl_v2 against lmd_ssl_v3_affinity

- **v2**: [`lmd_ssl_v2/data/instance_seg_v2_8nm_p256_census20261015_finetune.yaml`](../lmd_ssl_v2/data/instance_seg_v2_8nm_p256_census20261015_finetune.yaml),
  the fine-tuning data of v2's affinity arms, and
  [`lmd_ssl_v2/data/instance_seg_v2_8nm_p256_census20261015_test.yaml`](../lmd_ssl_v2/data/instance_seg_v2_8nm_p256_census20261015_test.yaml).
  The volumes of the second file, without `jiefu_cerebellum`, are the test split of mia-evals'
  `lmd_neuron_instance_v2`.
- **v3**: the base config for fine-tuning. The test and fit volumes are those of the split page on 2026-12-16.
  They have no config and no mia-evals task yet.

Terms:

- LMD is `/groups/miaai/miaai/lmd-v0.0.1/data`. The volumes outside it stay with the teams that own them, in
  their folders or in a public bucket.
- GVox is 10^9 voxels at the finest stored level, counted inside an entry's box, labeled or not. For a zebra
  finch cube the box is its label array.
- The *fit split* is the set of volumes on which mia-evals chooses the post-processing settings and the
  checkpoint. A model may train on them.

In the rows by dataset, a cell gives the entries, their size and, for fine-tuning data, their share of an
epoch.

| | lmd_ssl_v2 | lmd_ssl_v3_affinity |
| --- | --- | --- |
| **Fine-tuning data** | | |
| LMD census | 2026-10-15 | 2026-12-16 |
| Entries | 41: 8 volumes and 33 zebra finch cubes | 109 |
| ... EM / ExM | 39 / 2 | 96 / 13 |
| ... from LMD / outside LMD | 8 / 33 (the cubes) | 66 / 43 (the cubes, 5 optic lobe boxes, 5 male CNS boxes) |
| Size | 11.5 GVox | 65,703 GVox |
| ... EM / ExM | 11.45 / 0.09 GVox | 65,639 / 64 GVox |
| Sampling rule | every volume equally often; the 33 cubes count as one volume | an entry is drawn in proportion to its size ** 0.4; the five male CNS boxes count as one volume, every other box as its own |
| Share of an epoch, EM / ExM | 77.8% / 22.2% | 94.8% / 5.2% |
| Largest datasets, by share of an epoch | every volume 11.1% | male CNS 35.6%, optic lobe 34.7% |
| Patch and voxel size | 256³ at 8 nm | same; three ExM entries on a finer grid |
| Normalization | 8-bit volumes: stored value / 255; the two 16-bit volumes: p0.1-p99.9 window | every entry: p0.1-p99.9 window of its volume |
| **Fine-tuning data by dataset, EM** | | |
| Kasthuri, mouse cortex | AC3: 0.10 GVox, 11.1% | AC3: 0.10 GVox, 0.14% |
| CREMI, Drosophila | samples A and B: 0.39 GVox, 22.2% | samples A and B: 0.39 GVox, 0.21% |
| fish2, zebrafish | quadcube1: 5.5 GVox, 11.1% | doublecube2 and quadcube1 to 3: 24.8 GVox, 2.9% |
| Hemibrain, Drosophila | a 1024³ box of the ellipsoid body crop: 1.1 GVox, 11.1% | the 10,000³ crop: 1,000 GVox, 5.6% |
| Male CNS, Drosophila | mito crop 182: 4.3 GVox, 11.1% | 40 mito crops: 12.9 GVox, 8.2%; five boxes of the whole volume, read from the bucket: 51,758 GVox, 27.4% |
| Optic lobe, Drosophila | none | five boxes: 11,972 GVox, 34.7% |
| MANC, Drosophila | none | crop 001: 256 GVox, 3.3% |
| PYR CA3, mouse hippocampus | none | three crops: 614 GVox, 9.0% |
| MICrONS minnie65, mouse cortex | none | the hand-checked box: 0.025 GVox, 0.08% |
| Zebra finch j0126 | 33 cubes: 0.13 GVox, 11.1% | the same 33 cubes: 0.13 GVox, 3.2% |
| **Fine-tuning data by dataset, ExM** | | |
| LICONN dentate gyrus, mouse | the hand-painted box: 0.044 GVox, 11.1% | the same box: 0.045 GVox, 0.10% |
| LICONN cortex, mouse | none | half B of the field: 0.043 GVox, 0.10% |
| ExPID82, mouse hippocampus | none | five boxes: 63.0 GVox, 4.3% |
| FlyID49, Drosophila | field 40XW005: 0.044 GVox, 11.1% | 40XW005 (its first box), 40XW002 and mirrorscope-central: 0.14 GVox, 0.31% |
| Optic lobe ExM volumes, Drosophila | none | PPS, lobeTm1 and Valentina iSIM: 0.27 GVox, 0.39% |
| **Test data** | | |
| mia-evals task | `lmd_neuron_instance_v2` | `lmd_neuron_instance_v3`; its EM and ExM volumes are also tasks of their own, `em_neuron_instance_v1` and `exm_neuron_instance_v1` |
| Volumes | 7 | 20 |
| ... EM / ExM | 4 / 3 | 13 / 7 |
| Size | 11.8 GVox | 27.2 GVox |
| ... EM / ExM | 11.1 / 0.7 GVox | 24.7 / 2.5 GVox |
| Test volumes whose specimen is also in the fine-tuning data | 5 of 7 (not LICONN hippocampus, not ExPID82) | 18 of 20 (not LICONN hippocampus, not phDye19) |
| Fit split | the 8 fine-tuning volumes, 11.4 GVox | 11 volumes, 5.9 GVox: 7 fine-tuning volumes and 4 boxes inside fine-tuning volumes |
| **Test data by dataset, EM** | | |
| Kasthuri, mouse cortex | AC4: 0.10 GVox | AC4: 0.10 GVox |
| CREMI, Drosophila | sample C: 0.20 GVox | sample C: 0.20 GVox |
| fish2, zebrafish | doublecube1: 8.4 GVox | doublecube1 and quadcube4: 13.9 GVox |
| Hemibrain, Drosophila | none | four 1000³ cubes (alpha lobe, calyx, protocerebral bridge, gamma lobe): 4.0 GVox |
| Male CNS, Drosophila | mito crop 164: 2.4 GVox | mito crops 164, 044 and 194: 4.5 GVox |
| MANC, Drosophila | none | two 1000³ boxes of crop 002: 2.0 GVox |
| **Test data by dataset, ExM** | | |
| LICONN hippocampus, mouse | the hand-painted box: 0.044 GVox | the same box: 0.045 GVox |
| LICONN dentate gyrus, mouse | none | the proofread box of 2026-12-09: 0.090 GVox |
| ExPID82, mouse hippocampus | one box of 1024 x 1024 x 534 voxels: 0.56 GVox | two boxes of 1024 x 1024 x 1051 voxels: 2.2 GVox |
| FlyID49, Drosophila | field 40XW006: 0.11 GVox | 40XW006 and the second box of 40XW005: 0.15 GVox |
| Optic lobe ExM volumes, Drosophila | none | phDye19, the hand-painted box: 0.045 GVox |

### What became of v2's volumes

- **12 volumes and the 33 zebra finch cubes keep their role.** Kasthuri AC3, CREMI A and B, fish2 quadcube1,
  LICONN dentate gyrus, FlyID49 40XW005 and the cubes are fine-tuning data again. Kasthuri AC4, CREMI C, fish2
  doublecube1, LICONN hippocampus, FlyID49 40XW006 and mito crop 164 are test volumes again.
- **ExPID82's test box is replaced** by two larger boxes of the same volume. v3 reads the volume from the store
  `crop-001_fullvol`, where the labels sit on the image correctly. In `crop-002_sub`, which v2 read, they sit
  one image voxel off along z and x.
- **Three volumes are not in v3.** The ellipsoid body crop holds the test regions of mia-evals' ellipsoid-body
  tasks. One very large body fills 30% of mito crop 182. `jiefu_cerebellum` has over-fragmented labels, and v2
  did not score it either.

### Notes

- **v3 draws its small volumes far less often than v2 did.** v2 drew every volume equally often, so Kasthuri
  AC3 gave 11.1% of an epoch. v3 draws by size, and AC3 gives 0.14%. The male CNS and the optic lobe together
  give 70.3%.
- **The same box can differ by a few voxels per side between the two versions.** lmd-configs measured the
  boxes again on 2026-12-01, at the full resolution of the labels.
- **A box is not labeled throughout.** The labeled share of v3's fine-tuning boxes runs from 44.5% (FlyID49
  mirrorscope-central) to 100% (CREMI). mia-train trains an unlabeled voxel inside a box as background.

### Where the numbers come from

The folders named here are in `/nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/probes/`.

- **Sizes**: the boxes in the config files and, for the 33 cubes, their label arrays. The boxes of v3's test
  and fit volumes are in `split_page/facts.json`.
- **Shares of an epoch**: v3's are the probabilities that miao prints when it loads a config.
  `data_configs_20261216/check.py` saves them in `summary.json`. v2's file has no size exponent, so miao draws
  its entries in proportion to their `weight`: 1 for each volume and 1/33 for each cube.
- **Read times**: `malecns_bucket_20261216/smoke/read_times.py` (9 patches from the bucket, 14 from disk; its
  printout ends `smoke_156701247.log` in that folder).
