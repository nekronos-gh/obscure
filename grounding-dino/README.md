# OBSCURE — Grounding DINO Detection

Semantic detection stage of OBSCURE's Analysis Engine. It uses a pretrained Grounding DINO Tiny model to locate objects in images and videos based on a text prompt and generates a JSON redaction plan containing their bounding boxes.

Video processing supports configurable frame sampling to reduce inference costs. 

## Setup

Python 3.12 is recommended. Create and activate a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For CPU execution, install PyTorch and the remaining dependencies:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install transformers pillow opencv-contrib-python
```

If `opencv-python` is already installed, uninstall it before installing `opencv-contrib-python`. Both provide the same `cv2` module and should not coexist in the same environment. The contrib package is recommended for future tracking extensions.

For NVIDIA GPU execution, install a CUDA-enabled PyTorch build compatible with your system using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) instead of the CPU-only build above.

The script automatically selects CUDA if `torch.cuda.is_available()` returns `True`; otherwise, it runs on the CPU. This selection applies to model inference, not video decoding or encoding, which normally run on the CPU.

Model weights are downloaded on the first run and cached locally. Inference is performed locally; no external inference API is required.

## Usage

### Input arguments

| Argument | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `--image` | `str` | One of image/video | — | Path to an input image readable by Pillow. |
| `--video` | `str` | One of image/video | — | Path to an input video readable by OpenCV. |
| `--prompt` | `str` | Yes | — | Text describing the objects to detect. Separate multiple targets with periods. |
| `--box-threshold` | `float` | No | `0.35` | Minimum detection score threshold for retaining candidate boxes. |
| `--text-threshold` | `float` | No | `0.25` | Threshold used to associate text tokens with detections. |
| `--frame-stride` | `int` | No | `1` | Run Grounding DINO every N video frames. Must be at least 1. |
| `--visualize` | Flag | No | `False` | Generate an annotated output video. Images are always annotated. |
| `--output-dir` | `str` | No | `outputs` | Directory in which generated files are saved. |

Exactly one of `--image` and `--video` must be provided. Both thresholds must be between 0 and 1, and the prompt must not be empty. A frame stride greater than 1 is only supported for videos.

### Image detection

```bash
python detect.py --image images/lenna.png --prompt "human face. hat." --box-threshold 0.25 --text-threshold 0.20
```

### Video detection

Process every frame and generate only the JSON redaction plan:

```bash
python detect.py --video videos/train.mp4 --prompt "train."
```

Run inference every five frames:

```bash
python detect.py --video videos/train.mp4 --prompt "train." --frame-stride 5 --visualize --output-dir outputs/stride5
```

## Supported input formats

Image processing uses Pillow (`Image.open()`), which decodes the input and converts it to RGB. Typical supported formats include JPEG (`.jpg`, `.jpeg`), PNG (`.png`), BMP (`.bmp`), WebP (`.webp`) and TIFF (`.tif`, `.tiff`). Animated or multi-page images are processed as a single image (first frame/page).

Video processing uses OpenCV (`cv2.VideoCapture`), which automatically selects a video decoding backend, typically FFmpeg on Linux with the pip packages. Typical supported containers include MP4 (`.mp4`), Matroska (`.mkv`), AVI (`.avi`), QuickTime (`.mov`), WebM (`.webm`) and MPEG (`.mpeg`, `.mpg`). Actual compatibility depends on the installed libraries, backend and codecs; extensions are not explicitly restricted by the script.


## Outputs

Files are saved in `outputs/` by default, or in the directory specified by `--output-dir`.

| File | Image input | Video input | Description |
| --- | --- | --- | --- |
| `redaction.json` | Always | Always | Machine-readable redaction plan for the Redaction Engine. |
| `detections.jpg` | Always | — | Image annotated with bounding boxes, labels and scores. |
| `detections.mp4` | — | With `--visualize` | Annotated video containing bounding boxes, labels, scores, frame IDs and detection sources. |


### Output format

| Field | Type | Description |
| --- | --- | --- |
| `image` / `video` | `str` | Original input file path. |
| `width`, `height` | `int` | Original media dimensions in pixels. |
| `prompt` | `str` | Original user prompt. |
| `bbox_format` | `str` | Bounding box convention (`xyxy`). |
| `coordinate_space` | `str` | Coordinate units (`pixels`). |
| `regions` | `list` | Detected regions (top-level for images, per frame for videos). |
| `label` | `str` | Text phrase associated with the detected object. |
| `score` | `float` | Model detection score; not a calibrated probability. |
| `bbox` | `list[int]` | Bounding box `[xmin, ymin, xmax, ymax]`. |

Additional video-specific fields:

| Field | Type | Description |
| --- | --- | --- |
| `fps` | `float` | Nominal input video frame rate. |
| `frame_count` | `int` | Actual number of successfully decoded and processed frames. |
| `frame_stride` | `int` | Interval between model inferences. |
| `frames` | `list` | Ordered list of per-frame detection entries. |
| `frame_id` | `int` | Zero-based frame index. |
| `source` | `str` | `dino` for fresh inference or `reused` for copied detections. |
| `detection_frame` | `int` | Frame index at which the detections were originally obtained. |
| `inference_count` | `int` | Total number of Grounding DINO inferences. |

Coordinates are relative to the original image or video frame, with the origin at the top-left corner. Minimum coordinates are inclusive and maximum coordinates are exclusive:

```text
0 <= xmin < xmax <= width
0 <= ymin < ymax <= height
```


## Current limitations

- Tracking, interpolation and adaptive frame selection are not implemented yet.
- Static bounding box reuse can miss moving objects, newly appearing objects and scene changes. Larger strides may reduce redaction coverage.
- Detection quality depends on the prompt, visual content and thresholds.
- An empty `regions` list means no regions were retained (or the latest empty detection was reused), not that sensitive objects are necessarily absent.
- Video processing assumes fixed frame dimensions and uses nominal FPS rather than preserving individual timestamps. A decoding failure can result in fewer processed frames than expected.
- Annotated videos do not preserve audio; audio handling belongs to the final multimedia encoding stage.


## References

- [Grounding DINO — official repository](https://github.com/IDEA-Research/GroundingDINO)
- [Grounding DINO — Transformers documentation](https://huggingface.co/docs/transformers/model_doc/grounding-dino)
- [Grounding DINO Tiny — pretrained model](https://huggingface.co/IDEA-Research/grounding-dino-tiny)
- [Grounding DINO — research paper](https://arxiv.org/abs/2303.05499)
- [OpenCV — Video I/O documentation](https://docs.opencv.org/4.x/dd/de7/group__videoio.html)
- [Pillow — image file formats](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html)
