# Vehicle Detection & Tracking Pipeline
Version 0.1.0 processes local prerecorded traffic videos with YOLO26n on CPU by default. It writes a silent annotated MP4 with class, confidence and optional session track ID. This educational ADAS prototype is intended for offline experiments.

## Run
Install uv and Python 3.12 or 3.13. From the project root, use a fresh project environment. If the directory already has a personal virtual environment, set `UV_PROJECT_ENVIRONMENT=.venv-mvp` in your shell before syncing. On PowerShell use `$env:UV_PROJECT_ENVIRONMENT = ".venv-mvp"`. The base environment supports offline tests. The `yolo` extra installs inference dependencies.

```sh
uv sync --locked --extra yolo
uv run --locked --extra yolo vehicle-track traffic.mp4 tracked.mp4 --config configs/default.yaml
uv run --locked --extra yolo vehicle-track traffic.mp4 detected.mp4 --detection-only
```

On Windows hosts that block generated console launchers through Application Control, invoke the same CLI with Python. From this project's isolated environment:

```powershell
.venv-mvp/Scripts/python -m vehicle_pipeline.cli traffic.mp4 tracked.mp4 --config configs/default.yaml
```

The output directory must exist and the destination filename must be new. Set `model` to a local copy of the official detection checkpoint for offline inference. A bare `yolo26n.pt` allows Ultralytics to download it on first use. Relative paths resolve from the working directory. Use a trusted checkpoint. [Official YOLO26 models](https://docs.ultralytics.com/models/yolo26/) · [Prediction API](https://docs.ultralytics.com/modes/predict/)

## Configuration
| YAML key | Default | Meaning |
|---|---|---|
| model | yolo26n.pt | Detection checkpoint path |
| device | cpu | Ultralytics device string, such as `"0"` on a CUDA installation |
| classes | car, truck, bus, motorcycle, bicycle, person | Nonempty list of distinct canonical labels |
| confidence | 0.25 | Minimum prediction confidence in [0,1] |
| image_size | 640 | Positive inference image size in pixels |
| max_detections | 300 | Positive limit per image |
| tracking | true | Enable centroid association |
| max_distance | 60 | Inclusive Euclidean gating distance in pixels |
| max_missed | 5 | Consecutive empty observations a track can survive |

Omit association settings when YAML disables tracking. The CLI flag overrides a tracking-enabled configuration for one run. An empty detection list produces an ordinary video frame.

## Operating limits
OpenCV needs a working decoder and MP4V encoder. Minimal Linux systems may need the OpenCV wheel's shared-library dependencies, including libGL. Processing uses no windows or camera. MP4 output requires even dimensions. It preserves source size and nominal FPS and discards audio. When OpenCV reports a failed read, the source accepts EOF only after the reported number of frames. Unknown or inaccurate frame counts can cause a valid file to be rejected. The adapter retries once at a known remaining index if the backend confirms the seek. [OpenCV VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html)

Centroid identities can fragment across occlusions or swap during crossings. Detection quality depends on the checkpoint and scene. The pipeline has no vehicle-control interface or safety certification.

## Project guide
- [Requirements and scope](docs/requirements.md)
- [Architecture and class relationships](docs/architecture.md)
- [Coordinate, timing and failure contracts](docs/contracts.md)
- [Testing and measurement boundaries](docs/testing.md)
- [Development rules](AGENTS.md) and [change history](CHANGELOG.md)

## Distribution
The project supplies source, tests and a dependency lock. Obtain the model separately. Ultralytics describes AGPL-3.0 and Enterprise licensing for its software and models. Repository licensing and redistribution of bundled dependencies or weights require a release decision. [Ultralytics licensing](https://www.ultralytics.com/license)

The installed Python distribution metadata identifies OpenCV as Apache 2.0, Ultralytics as AGPL-3.0, and NumPy and PyTorch as carrying multiple component licenses. Review the license files of the exact wheels selected for distribution, including bundled native libraries.
