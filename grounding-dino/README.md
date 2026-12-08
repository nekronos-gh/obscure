# OBSCURE — Grounding DINO Detection

Analysis Engine for text-guided object detection in images and videos. Generates bounding boxes as a JSON redaction plan; no redaction filters are applied.

## Setup

Python 3.12 recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install transformers pillow opencv-contrib-python
```

For GPU execution, use a CUDA-enabled [PyTorch build](https://pytorch.org/get-started/locally/) instead. CUDA is selected automatically when available; otherwise DINO runs on CPU. Model weights are cached after the first download. Do not install `opencv-python` alongside `opencv-contrib-python`.

## Usage

```bash
python detect.py --image images/lenna.png --prompt "human face. hat."
python detect.py --video videos/train.mp4 --prompt "train."
python detect.py --video videos/train.mp4 --prompt "train." --frame-stride 10 --temporal-method kcf --scene-detection --visualize --output-dir outputs/kcf10
```

Provide exactly one input (`--image` or `--video`) and a non-empty prompt. Separate targets with periods.

| Option | Default | Description |
| --- | --- | --- |
| `--image PATH` | — | Input image (JPEG, PNG, etc.). |
| `--video PATH` | — | Input video (MP4, MKV, MOV, etc.; codec support varies). |
| `--prompt TEXT` | Required | Target descriptions. |
| `--box-threshold FLOAT` | `0.35` | Detection threshold, [0, 1]. |
| `--text-threshold FLOAT` | `0.25` | Text-token threshold, [0, 1]. |
| `--frame-stride INT` | `1` | Scheduled inference every N frames (N ≥ 1). |
| `--temporal-method METHOD` | `reuse` | `reuse`, `interpolation`, `kcf` or `csrt`. |
| `--match-iou FLOAT` | `0.1` | Minimum overlap for interpolation matching, (0, 1]. |
| `--scene-detection` | Off | Force inference at detected scene cuts. |
| `--scene-threshold FLOAT` | `0.25` | Cut sensitivity, (0, 1]; lower is more sensitive. |
| `--visualize` | Off | Save annotated video (images always annotated). |
| `--output-dir PATH` | `outputs` | Output directory. |

## Temporal methods (video)

| Method | Description |
| --- | --- |
| `reuse` | Keep the latest boxes unchanged. |
| `interpolation` | Match same-label boxes by IoU and interpolate between detections. |
| `kcf` | Fast visual tracking with periodic DINO refreshes. |
| `csrt` | Typically slower, more robust visual tracking. |

Stride 1 runs DINO on every frame. Larger strides use the selected method between inferences. Tracking failures and optional scene cuts can trigger extra detections; interpolation also detects interval endpoints when needed.

## Code

| File | Main functions / responsibility |
| --- | --- |
| `detect.py` | `load_model()`, `detect_objects()`, `process_detections()`, `save_redaction_plan()`, `draw_detections()`, `main()` — model, CLI and images. |
| `video.py` | `process_video()`, `draw_video_detections()` — video decoding, temporal processing and output. |
| `interpolation.py` | `iou()`, `match_regions()`, `interpolate_regions()` — association and box interpolation. |
| `tracking.py` | `create_tracker()`, `initialize_trackers()`, `update_trackers()` — KCF/CSRT. |
| `scene.py` | `SceneDetector.update()` — adjacent-frame scene-cut detection. |

## Outputs

- `redaction.json`: image `regions` or video `frames[].regions`, each with `label`, `score` and `bbox` (`[xmin, ymin, xmax, ymax]`, integer pixels, exclusive upper bounds). Video frame IDs start at zero; scores may be `null` for estimated boxes.
- `detections.jpg`: annotated image.
- `detections.mp4`: optional annotated video without audio.


See `analysis_engine.tex` for the detailed technical documentation.
