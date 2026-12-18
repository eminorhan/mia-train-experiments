# generative_pretraining

Flow matching on raw voxels (mia-train's `flow_matching` algorithm, JiT-style) as a generative pretraining
objective for our ViT encoders. The encoder predicts a clean crop from a noised copy of it, and
`src/sample.py` generates new crops from a trained run.

The first arm is a demo on one volume: does the loss fall, and do the generated samples improve with training?

## Arm 1a: one hemibrain volume

| | |
|---|---|
| Config | [`1a_hemibrain.toml`](1a_hemibrain.toml) |
| Data | the LMD hemibrain 10k volume, `em-drosophila-flyem-hemibrain/crop-003_10k`: FIB-SEM, 10,000³ voxels at 8 nm, uint8 values divided by 255 |
| Split | training reads x below 9,000; validation reads the slab x from 9,000 to 10,000 |
| Model | `dinov3_vit3d`, ViT-L, 256³ crops, patch 8, starting from Meta's DINOv3 ViT-L (LVD) weights |
| Algorithm | `flow_matching` with JiT's noise settings; `ema_decay = 0.999`, for a run this short |
| Run | 25,000 steps, one crop per GPU on the 8 GPUs of one H100 node (global batch 8), learning rate 3e-4 |
| Code | mia-train `b57d1f9`, miao 0.6.0 (`f5d14db`), as read-only copies |

## Running it

```bash
bash generative_pretraining/submit.sh --smoke 1a_hemibrain   # 40 steps in the run's layout, then 2 samples
bash generative_pretraining/submit.sh 1a_hemibrain           # the run
bash generative_pretraining/sample.sh <run directory> <step> [ema|online] [number of samples]
```

Everything a job writes is under `/nrs/scicompsoft/orhane/mia-train-experiments/generative_pretraining/`:
`runs/` (run directories), `jobs/` (job scripts, LSF logs, the frozen configs of a run), `eval/samples/`
(generated samples, one OME-Zarr each) and `probes/samples_page/` (the page with the loss curves and the samples).

## Results

Not yet: the run has not finished.
