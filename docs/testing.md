# Test guide
From the project root use an isolated environment. Dependency installation needs package-index access or a populated uv cache. Test execution after installation is offline.

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The default suite uses manufactured boxes, a fake predictor and a four-frame 96 × 64 MJPEG file generated in a pytest temporary directory. OpenCV actually decodes the source and encodes and decodes the resulting MP4. Targeted fakes exercise failed reads, metadata errors, encoder failures and resource cleanup. CI runs the base environment on Ubuntu.

For a real inference check, install the yolo extra and set `VEHICLE_YOLO_CHECKPOINT` to the absolute path of a local official yolo26n.pt. Run `uv run --locked --extra yolo pytest -q -m real_model`. The opt-in test runs CPU inference at 320 pixels on the library's packaged bus photograph and checks a bus observation and original-image bounds. It skips when the checkpoint variable is unset.

## Measurement boundaries
The CLI logs the frame count, source FPS, total processing-loop seconds and frames divided by loop duration. Per-stage mean and linear-interpolated P95 latencies are in milliseconds. Frame timing starts before decoding and ends after the encoder write call. Session timing also includes the terminal read. Both exclude model construction, encoder flush, output verification and publication. Detector timing includes preprocessing, inference, postprocessing and transfer of box data to CPU, which waits for the relevant device work. Disabled tracking has no latency samples. The first inference is included, with no explicit warm-up. Exact percentiles require retaining per-frame timing samples.

These tests establish functional behavior. A repeatable benchmark should record CPU/GPU model, OS, library versions, device, clip hash and dimensions, settings, warm-up frame count and repetitions. Accuracy and identity metrics require annotated ground truth and a defined evaluation protocol.

## MVP verification record
On Windows x64, the Python 3.12 offline suite passed 42 tests and skipped the explicit real-model case. With a local yolo26n.pt, all 43 passed on CPU. The integration case also generates a three-frame clip from the test photograph, runs the tracking CLI, and reopens its MP4. These are short controlled inputs. Natural traffic footage, Linux CI execution and GPU behavior remain unverified.

The default suite requires no model installation. The real-model check used Ultralytics 8.4.260, PyTorch 2.16.0 and OpenCV 5.1.0. Full-length traffic validation and formal benchmarks remain future work.
