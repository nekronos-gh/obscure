# OBSCURE — Grounding DINO Detection

Semantic detection stage of OBSCURE's Analysis Engine. It uses a pretrained Grounding DINO Tiny model to locate objects in an image based on a text prompt and generates a JSON redaction plan containing their bounding boxes. 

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
pip install transformers pillow
```

For NVIDIA GPU execution, install a CUDA-enabled PyTorch build compatible with your system using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/), instead of the CPU-only build above.

The script automatically selects CUDA if `torch.cuda.is_available()` returns `True`; otherwise, it runs on the CPU. 

### Input arguments

| Argument | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `--image` | `str` | Yes | — | Path to an input image readable by Pillow (e.g. JPEG or PNG). |
| `--prompt` | `str` | Yes | — | Text describing the objects to detect. Separate multiple targets with periods. |
| `--box-threshold` | `float` | No | `0.35` | Minimum detection score used to retain candidate boxes. |
| `--text-threshold` | `float` | No | `0.25` | Threshold used to associate text tokens with detections. |

Example with custom thresholds:

```bash
python detect.py --image images/test.jpg \
    --prompt "human face. dog." \
    --box-threshold 0.25 --text-threshold 0.20
```

## Processing pipeline

1. `load_model()` loads the pretrained `IDEA-Research/grounding-dino-tiny` model and its processor, and selects evaluation mode.
2. `detect_objects()` normalizes the prompt, preprocesses the image and text, runs inference without gradients, and converts model predictions into bounding boxes in original-image pixel coordinates, scores and text labels.
3. `process_detections()` converts tensors into JSON-compatible values, rounds bounding boxes outwards, clips them to image boundaries and discards invalid boxes.
4. `save_redaction_plan()` writes the detected regions and image metadata to JSON.
5. `draw_detections()` saves an annotated copy of the input image for visual inspection.

## Outputs

The script generates two files in `outputs/`:

- `redaction.json`: machine-readable redaction plan for the Redaction Engine.
- `detections.jpg`: input image annotated with bounding boxes, labels and scores. This is a debugging image, not an anonymized image.

Example `redaction.json` (illustrative values):

```json
{
    "image": "images/test.jpg",
    "width": 1920,
    "height": 1080,
    "prompt": "person. car.",
    "bbox_format": "xyxy",
    "coordinate_space": "pixels",
    "regions": [
        {
            "label": "person",
            "score": 0.89,
            "bbox": [120, 80, 241, 391]
        },
        {
            "label": "car",
            "score": 0.76,
            "bbox": [650, 300, 951, 581]
        }
    ]
}
```

### Output format

| Field | Type | Description |
| --- | --- | --- |
| `image` | `str` | Original input image path. |
| `width`, `height` | `int` | Original image dimensions in pixels. |
| `prompt` | `str` | Original user prompt. |
| `bbox_format` | `str` | Bounding box convention (`xyxy`). |
| `coordinate_space` | `str` | Coordinate units (`pixels`). |
| `regions` | `list` | Detected regions. Each contains the fields below. |
| `label` | `str` | Text phrase associated with the detected object. |
| `score` | `float` | Model detection score; not a calibrated probability. |
| `bbox` | `list[int]` | Bounding box `[xmin, ymin, xmax, ymax]`. |

Coordinates are relative to the original image, with the origin at the top-left corner. The minimum coordinates are inclusive and the maximum coordinates are exclusive:

```text
0 <= xmin < xmax <= width
0 <= ymin < ymax <= height
```

## Current limitations

- Only individual images are supported; video processing and tracking are not implemented yet.
- Detection quality depends on the prompt, image content and thresholds.
- An empty `regions` list means no detections passed the thresholds, not that sensitive objects are necessarily absent.
- Outputs are overwritten on each execution.
- Generated plans and annotated images should be reviewed before applying or distributing redacted content.

## References

- [Grounding DINO — official repository](https://github.com/IDEA-Research/GroundingDINO)
- [Grounding DINO — Transformers documentation](https://huggingface.co/docs/transformers/model_doc/grounding-dino)
- [Grounding DINO Tiny — pretrained model](https://huggingface.co/IDEA-Research/grounding-dino-tiny)
- [Grounding DINO — research paper](https://arxiv.org/abs/2303.05499)
