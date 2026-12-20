# Vehicle speed estimation from dashcam images

[![tests](https://github.com/Paratat-Udomkiat/dashcam-speed-estimation/actions/workflows/tests.yml/badge.svg)](https://github.com/Paratat-Udomkiat/dashcam-speed-estimation/actions/workflows/tests.yml)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-ee4c2c)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005ced)
![FastAPI](https://img.shields.io/badge/FastAPI-Docker-009688)

Predicting a car's speed (km/h) for every frame using **camera images only**: no GPS, wheel speed or IMU input.
Built for a deep learning course project on a subset of the [comma2k19](https://github.com/commaai/comma2k19) driving dataset,
then extended into a real-time service that runs on a laptop CPU.

| | Offline model (course submission) | Real-time service (`deploy/`) |
|---|---|---|
| Accuracy | **RMSE 1.212 km/h** on 9,600 held-out test frames | RMSE 2.09 km/h out-of-fold (68 drives) |
| Models | 17-model ensemble + test-time augmentation | 1 model per view, ONNX (top-down INT8) |
| Looks ahead | 2.8 s | 0.4 s |
| Time per frame | ~0.5-1.2 s CPU (estimated) | 37.6 ms median end to end over HTTP |

The two accuracy numbers are on different data (test set vs out-of-fold) and are not directly comparable; see
[Real-time deployment](#real-time-deployment).

![Predicted vs real speed on the 8 test drives](figures/test_predictions.png)

**Contents:** [Task](#task) · [Approach](#approach) · [Results](#results) · [Failure analysis](#why-drives-400-and-413-are-over-predicted-open-question)
· [Real-time deployment](#real-time-deployment) · [Run the web demo](#run-the-web-demo) · [Repository](#repository) · [Reproducing](#reproducing)

## Task

| Split | Drives | Frames |
|---|---|---|
| Train | 60 | 72,000 |
| Validation | 8 | 9,600 |
| Test (held out) | 8 | 9,600 |

Each drive is 1,200 consecutive 1164 x 874 frames at 20 Hz. Train and validation drives (68 in total) were used for
development with 3-fold drive-level cross-validation; the test drives were only used for evaluation.

## Approach

Speed is motion, so each model sees a short clip rather than a single frame. Two CNN branches look at the same frames
in two different views, and their predictions are blended by speed:

![Architecture](figures/architecture.svg)


| | Top-down branch | Front-view branch |
|---|---|---|
| View | Road warped to a 192 x 96 bird's-eye view, where road texture moves at a rate set by speed | Whole frame resized to 144 x 256, greyscale |
| Input tensor | 17 RGB frames (t-8 ... t+8) stacked: **51 x 192 x 96** | 5 frames 0.1 s apart + 5 frame differences: **10 x 144 x 256** |
| Backbone | ConvNeXt-Tiny (ImageNet-1k), stem widened to 51 channels | ConvNeXt-Nano (ImageNet-12k), stem adapted to 10 channels |
| Feature map after stage 4 | 768 x 6 x 3 | 640 x 4 x 8 |
| Parameters | 27.9 M | 15.0 M |
| Key augmentation | Speed augmentation: every 2nd frame with the label doubled | Time stretch (frame gap 1-4, label scaled), flip, shift |
| Ensemble | 12 models (6 all-data + 6 CV-fold) | 5 models (2 all-data + 3 CV-fold) |
| Test-time augmentation | Stride-2 window (output / 2) below 55 km/h | Frame gaps 1+2 (+3 below 60 km/h), each with horizontal flip |

Final prediction:

```
mix = 0.5 * top_down + 0.5 * front_view
w   = 1 / (1 + exp(-0.2 * (front_view - 16)))     # front view alone near standstill, 50/50 at speed
raw = (1 - w) * front_view + w * mix
pred = rolling median, then rolling mean over 41 frames per drive  -  0.586 km/h (out-of-fold bias)
```

The front view is stronger near standstill, where the bird's-eye texture barely moves; the top-down view is stronger
at speed. Layer-by-layer tensor shapes for both backbones are printed in the notebook.

## Model selection

- 3-fold cross-validation split by drive (stratified by mean speed), so no frames of a validation drive are seen in training.
- Blend weights, smoothing window and bias offset were chosen by **nested cross-fit** on out-of-fold predictions:
  for each held-out fold the configuration is picked on the other two folds only (nested CV RMSE 1.401 km/h).
- In the final stage a change was kept only if it lowered the nested CV RMSE by at least 0.02 km/h.

## Results

| Drive | 398 | 400 | 408 | 409 | 410 | 411 | 413 | 414 |
|---|---|---|---|---|---|---|---|---|
| RMSE (km/h) | 0.86 | 1.65 | 1.00 | 0.74 | 0.74 | 0.76 | 2.20 | 0.87 |
| Bias (km/h) | +0.16 | +1.36 | -0.47 | -0.14 | +0.48 | +0.42 | +1.81 | +0.06 |

Six of the eight drives are within 0.74-1.00 km/h. Drives 400 and 413 are over-predicted on average; that constant
offset accounts for most of their error, and its cause is still unknown.

How the test RMSE improved during development (the test set was evaluated 13 times; each configuration was fixed from
cross-validation before its test run, except the final choice between #12 and #13, which was made after seeing both):

| # | Change | Test RMSE (km/h) |
|---|---|---|
| 1 | ResNet-18 on 4 front-camera frames, 3 seeds | 4.94 |
| 3 | Top-down ConvNeXt-Tiny (17 frames) + optical-flow gate, centred smoothing | 2.82 |
| 4 | + speed augmentation | 2.53 |
| 5 | + models trained on all 68 drives, out-of-fold bias offset | 1.96 |
| 8 | + front-view branch (ConvNeXt-Tiny) | 1.54 |
| 11 | Front view on ConvNeXt-Nano (ImageNet-12k), 8 epochs | 1.27 |
| **12** | **Front view trained 15 epochs, soft speed blend (final)** | **1.212** |

The full table is in section 7 of the notebook.

## Why drives 400 and 413 are over-predicted (open question)

Analysed from saved predictions only; the test set was not evaluated again. Scripts and figures are in `analysis/`.

- The over-prediction comes from the top-down branch (bias +3.2 / +4.1 km/h on 400 / 413); the front view is
  close to unbiased (+0.7 / +0.8 km/h).
- It is a steady offset, not a few bad moments: 95% of frames are over-predicted and every 15 s quarter of both
  drives has a positive bias, with spikes on top.
- Ruled out as the main cause: camera horizon position and lane width (|Spearman| <= 0.19 with the per-drive bias),
  drive mean speed (0.00), and lack of training data (60-90 km/h holds about 10% of training frames).
- Acceleration raises the top-down error (RMSE 2.6 km/h at constant speed, 5.7 under strong acceleration) but
  shifts the bias by only -0.5 to +0.3 km/h, so it does not explain a steady offset.
- Validation drives with the same pattern (top-down high, front view fine) exist: 30, 40 and 24.
  Looking at their frames next to 400 / 413 did not show an obvious visual cause.

The cause is still unknown.

## Real-time deployment

The submitted system above is offline: it averages 17 models with test-time augmentation and smooths over a
centred 41-frame window, so the speed of frame t needs frames up to t+56 (2.8 s ahead) and an estimated 0.5-1.2 s
of CPU time per frame (passes x measured time per pass, ONNX / PyTorch). `deploy/` turns it into a service that runs on a laptop CPU in real time.

### Measured, not assumed

| Step | Script | Result |
|---|---|---|
| Checkpoints reproduce the saved out-of-fold predictions | `deploy/verify_reproduction.py` | all 3 folds match (max 0.05 km/h, fp16 rounding) |
| ONNX export matches PyTorch | `deploy/export_onnx.py` | max 0.00014 km/h over 2,760 validation frames |
| INT8 quantization | `deploy/quantize_int8.py` | dynamic INT8 kept for top-down, static INT8 rejected |
| Accuracy / latency / lookahead trade-off | `deploy/tradeoff_oof.py` | table below |
| API gives the offline numbers frame by frame | `deploy/check_api.py` | 0.0000 km/h difference on 2,400 raw JPEG frames |

### Trade-off (out-of-fold, 68 train+val drives, 81,600 frames)

All rows use out-of-fold predictions only. The bias correction is cross-fitted (for each fold, measured on the
other two). The OOF ensemble has no all-data models (they have no out-of-fold predictions), so 1.40 here is not
the 1.21 test result above.

| System | Smoothing | RMSE (km/h) | Lookahead | Compute per frame (CPU, ONNX) |
|---|---|---|---|---|
| Ensemble (9 fold models + TTA) | centred, 41 frames | 1.40 | 2.8 s | ~280 ms (estimated) |
| Ensemble | trailing, 9 frames | 1.87 | 0.8 s | ~280 ms (estimated) |
| One model per view | centred, 41 frames | 1.60 | 2.4 s | 18.9 ms |
| **One model per view (deployed)** | **trailing, 9 frames** | **2.09** | **0.4 s** | **18.9 ms** |
| One model per view | trailing, 41 frames | 3.76 | 0.4 s | 18.9 ms |
| One model per view | none | 2.28 | 0.4 s | 18.9 ms |

Going real-time costs about 0.7 km/h RMSE in exchange for 0.4 s instead of 2.8 s lookahead and ~15x less compute.
A long trailing window is worse than no smoothing at all: a trailing median then mean lags the true speed by about
one window, which hurts during acceleration and braking. The 9-frame window was picked from six candidates on the
same out-of-fold data, so 2.09 is slightly optimistic.

### Latency

Intel Core Ultra 9 185H (16 threads), plugged in, batch 1, median of 3 alternating rounds x 200 runs
(`deploy/benchmark_interleaved.py`, `deploy/quantize_int8.py`):

| Model | PyTorch fp32 | ONNX Runtime fp32 | ONNX dynamic INT8 |
|---|---|---|---|
| Top-down ConvNeXt-Tiny | 21.2 ms | 9.8 ms | **7.0 ms** (33 MB instead of 107 MB) |
| Front ConvNeXt-Nano | 22.1 ms | **9.1 ms** | 9.5 ms (no gain: no MatMul layers to quantize) |

- Static INT8 (QDQ, calibrated on training drives) was rejected: top-down RMSE 3.4 -> 8.0 km/h on fold 0 and
  about 4x slower than fp32 on this CPU.
- Dynamic INT8 accuracy was similar to fp32 (the small RMSE drop came from a bias shift, not a better model).
  Its activation scale is computed per batch, so results at batch 32 differ from batch 1 by about 0.1 km/h; the API
  runs batch 1.
- An earlier single PyTorch run measured 50.7 / 85.6 ms for the same models. Machine state, not code, changed;
  only the alternating-rounds numbers above are reported.

End to end through HTTP (JPEG decode + both views + both models + smoothing), 1,200-frame drives:

| Where | Median | p99 |
|---|---|---|
| Native Windows, 16 threads | 37.6 ms | 43-50 ms |
| Docker Desktop (WSL2), 4 threads | 46.3 ms | 72.4 ms |

The camera budget at 20 fps is 50 ms per frame. Natively it fits; in Docker the median fits but the slowest 1% of
frames do not. ONNX Runtime thread spinning had to be turned off: with two sessions run one after the other, the
idle pool kept spinning and the pair took 91 ms instead of 21 ms.

### API

One dashcam stream (1164 x 874 frames, 20 fps). Both views are built from the same frame. The speed of frame t is
returned with frame t+8.

```
POST /streams                  -> {"stream_id": ...}
POST /streams/{id}/frames      body: one JPEG/PNG frame  -> predictions that became ready
POST /streams/{id}/end         predict the last 8 frames and close the stream
GET  /health
```

```bash
py -3.10 deploy/export_onnx.py --data-root ../final_Project      # writes deploy/onnx/{td,fg}.onnx
py -3.10 deploy/quantize_int8.py --data-root ../final_Project    # writes deploy/onnx/td_int8_dynamic.onnx
docker compose up --build                                        # mounts deploy/onnx at /models
```

The model files are not in the repository; the container mounts them read-only. `tests/` (18 tests, fake model,
no model files needed) and the Docker build run in GitHub Actions.

## Run the web demo

A browser page that plays a drive through the API frame by frame and shows the camera image, the live predicted
speed, the true speed, running RMSE, API time per frame and a speed-over-time chart. You can also upload your own
dashcam clip (only the prediction is shown, since a clip has no true speed).

![Web demo in upload mode: a 60 s clip of validation drive 14, predicted speed only](figures/demo.png)

**Needs:** Python 3.10, the comma2k19 data folder, and the ONNX files in `deploy/onnx/` (built once, below).

```bash
# 1. install the service dependencies
py -3.10 -m pip install -r deploy/api/requirements.txt pandas

# 2. build the model files once (needs the training checkpoints)
py -3.10 deploy/export_onnx.py   --data-root ../final_Project
py -3.10 deploy/quantize_int8.py --data-root ../final_Project

# 3. start the demo (the API is served inside it at /api)
py -3.10 deploy/demo_web.py --data-root ../final_Project      # --port 8001 by default
```

Open <http://127.0.0.1:8001>, then:

1. **Dataset drive:** pick a drive and press **Play**. Only fold-0 validation drives are listed, so the deployed
   fold-0 models have never trained on them. Keep *Real-time pace* on to play at 20 fps.
2. **Upload clip:** choose a video file (forward-facing dashcam, ideally a similar camera position to comma2k19).
   Frames are re-encoded by the browser, so accuracy is lower than on the original JPEGs.

Speeds appear 8 frames (0.4 s) after the camera frame, as in the API. On the machine above a frame takes about
40 ms, inside the 50 ms budget at 20 fps. Use `http://127.0.0.1`, not `localhost`: on Windows `localhost` tries
IPv6 first and each request becomes slower.

### Other ways to test it

| Goal | Command |
|---|---|
| Unit tests, no models or data needed | `py -3.10 -m pytest tests` |
| Run the API alone (port 8000) | `docker compose up --build`, or `py -3.10 -m uvicorn deploy.api.app:app --port 8000` |
| Check the API is up | open <http://127.0.0.1:8000/health> (`503` until the models are loaded) |
| Stream one drive from the terminal | `py -3.10 deploy/demo_stream.py --data-root ../final_Project --drive 14` (API must be running) |
| Compare the API against the offline pipeline | `py -3.10 deploy/check_api.py --data-root ../final_Project` |

## Repository

```
speed_estimation.ipynb   full pipeline with outputs: data prep, both branches, tensor shapes, selection, test evaluation, plot
src/
  preprocess.py, build_memmap_index.py, Make_CV_Folds.py     frame index and drive-level CV folds
  precompute_topdown.py, precompute_fullimage.py              bird's-eye and front-view image caches (uint8 memmaps)
  comma_utils.py, topdown_utils.py, train_topdown.py          top-down branch
  td_stride_tta.py                                            top-down stride-2 test-time augmentation
  frontgray_utils.py, train_frontgray_nano.py                 front-view branch
  frontgray_tta.py, fg_gap_tta_nano.py                        front-view temporal test-time augmentation
  build_oof_inputs.py, select_nested.py                       nested cross-fit selection on out-of-fold predictions
  final_test_eval.py                                          final blend, smoothing and test RMSE
figures/test_predictions.png
analysis/                                                     failure analysis of drives 400 / 413 (scripts, figures, CSVs)
deploy/
  verify_reproduction.py                                      re-run fold checkpoints against saved out-of-fold predictions
  model_zoo.py, export_onnx.py, quantize_int8.py              ONNX export, parity check, INT8
  benchmark_latency.py, benchmark_interleaved.py              CPU latency
  tradeoff_oof.py                                             accuracy / latency / lookahead table
  api/                                                        FastAPI service, streaming predictor, Dockerfile
  check_api.py                                                API vs offline pipeline on raw frames
  results/                                                    every number quoted above, as CSV
tests/                                                        pytest suite (runs in CI)
docker-compose.yml
```

## Reproducing

The dataset, image caches (~33 GB) and checkpoints are not included. Place the dataset in
`Comma_2k19_Driving_Dataset/` at the repository root, then run the notebook top to bottom with `RUN_HEAVY = True`
(preprocessing, training of 17 models and test-time augmentation; more than a day on one RTX 4060 Laptop GPU).
With `RUN_HEAVY = False` the notebook skips those steps and reuses existing outputs.

```bash
pip install -r requirements.txt
```

Python 3.10, PyTorch 2.6 (CUDA 12.4).

## Acknowledgements

Deep learning course project, 2026. Dataset: comma2k19 by comma.ai.
Design discussions were held with Google Gemini as part of the course requirements.
