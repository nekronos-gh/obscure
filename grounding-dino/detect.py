import argparse
import json
import math
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

from video import process_video


MODEL_ID = "IDEA-Research/grounding-dino-tiny"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"



# MODEL INIT
def load_model():

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)

    model.eval()

    return processor, model


# OBJECT DETECTION
def detect_objects(image, prompt, processor, model,
                   box_threshold=0.35, text_threshold=0.25):

    # Prepare the prompt
    prompt = prompt.strip().lower()

    if not prompt.endswith("."):
        prompt += "."

    # Preprocess the image and text
    inputs = processor(
        images=image,
        text=prompt,
        return_tensors="pt"
    ).to(DEVICE)

    # Model inference
    with torch.inference_mode():
        outputs = model(**inputs)

    # Post-process model predictions
    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[(image.height, image.width)]
    )

    return results[0]


# BOUNDING BOX POST-PROCESSING
def process_detections(detections, width, height):

    regions = []

    for box, score, label in zip(
        detections["boxes"],
        detections["scores"],
        detections["text_labels"]
    ):

        xmin, ymin, xmax, ymax = box.tolist()

        # Convert coordinates to integers and clip image boundaries
        xmin = max(0, math.floor(xmin))
        ymin = max(0, math.floor(ymin))
        xmax = min(width, math.ceil(xmax))
        ymax = min(height, math.ceil(ymax))

        # Discard invalid bounding boxes
        if xmin >= xmax or ymin >= ymax:
            continue

        regions.append({
            "label": label,
            "score": score.item(),
            "bbox": [xmin, ymin, xmax, ymax]
        })

    return regions


# JSON OUTPUT
def save_redaction_plan(image, image_path, prompt, regions,
                        output_path):

    redaction_plan = {
        "image": str(image_path),
        "width": image.width,
        "height": image.height,
        "prompt": prompt,
        "bbox_format": "xyxy",
        "coordinate_space": "pixels",
        "regions": regions
    }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(redaction_plan, file, indent=4)


# VISUALIZATION
def draw_detections(image, regions, output_path):

    annotated_image = image.copy()
    draw = ImageDraw.Draw(annotated_image)

    for region in regions:

        xmin, ymin, xmax, ymax = region["bbox"]
        label = region["label"]
        score = region["score"]

        draw.rectangle(
            [xmin, ymin, xmax - 1, ymax - 1],
            outline="red",
            width=3
        )

        draw.text(
            (xmin, max(0, ymin - 15)),
            f"{label}: {score:.2f}",
            fill="red"
        )

    annotated_image.save(output_path)


def main():

    parser = argparse.ArgumentParser()

    # Input type
    input_group = parser.add_mutually_exclusive_group(required=True)

    input_group.add_argument("--image", type=str)
    input_group.add_argument("--video", type=str)

    # Detection parameters
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--box-threshold", type=float, default=0.35)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--output-dir", default="outputs")

    parser.add_argument("--frame-stride", type=int, default=1,
                        help="Run Grounding DINO every N video frames")
    parser.add_argument("--visualize", action="store_true",
                        help="Generate an annotated output video")

    args = parser.parse_args()

    if args.frame_stride < 1:
        parser.error("--frame-stride must be >= 1")
    if args.image and args.frame_stride != 1:
        parser.error("--frame-stride is only supported for videos")
    if not args.prompt.strip():
        parser.error("--prompt must not be empty")
    if not all(0 <= value <= 1 for value in (args.box_threshold, args.text_threshold)):
        parser.error("Detection thresholds must be between 0 and 1")
    input_path = Path(args.image or args.video)
    if not input_path.is_file():
        parser.error(f"Input file not found: {input_path.resolve()}")

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize model only once
    print(f"Using device: {DEVICE}")
    print("Loading Grounding DINO...")

    processor, model = load_model()

    # IMAGE PROCESSING
    if args.image:

        image = Image.open(args.image).convert("RGB")

        detections = detect_objects(
            image,
            args.prompt,
            processor,
            model,
            args.box_threshold,
            args.text_threshold
        )

        print("\nRaw detections:")
        print(detections)

        regions = process_detections(
            detections,
            image.width,
            image.height
        )

        save_redaction_plan(
            image,
            args.image,
            args.prompt,
            regions,
            output_dir / "redaction.json"
        )

        draw_detections(
            image,
            regions,
            output_dir / "detections.jpg"
        )

        print(f"Detected objects: {len(regions)}")

    # VIDEO PROCESSING
    elif args.video:

        process_video(
            args.video,
            args.prompt,
            processor,
            model,
            detect_objects,
            process_detections,
            args.box_threshold,
            args.text_threshold,
            output_dir,
            frame_stride=args.frame_stride,
            visualize=args.visualize
        )


if __name__ == "__main__":
    main()
