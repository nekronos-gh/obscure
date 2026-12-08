import argparse
import json
import math
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection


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

    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--box-threshold", type=float, default=0.35)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--output-dir", default="outputs")

    args = parser.parse_args()

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load image
    image = Image.open(args.image).convert("RGB")

    # Initialize model
    print(f"Using device: {DEVICE}")
    print("Loading Grounding DINO...")

    processor, model = load_model()

    # Run inference
    print(f"Processing prompt: {args.prompt}")

    detections = detect_objects(
        image,
        args.prompt,
        processor,
        model,
        args.box_threshold,
        args.text_threshold
    )

    # Print model detections
    print("\nRaw detections:")
    print(detections)

    # Process bounding boxes
    regions = process_detections(
        detections,
        image.width,
        image.height
    )

    # Save redaction plan
    save_redaction_plan(
        image,
        args.image,
        args.prompt,
        regions,
        output_dir / "redaction.json"
    )

    # Save annotated image
    draw_detections(
        image,
        regions,
        output_dir / "detections.jpg"
    )

    print(f"\nDetected objects: {len(regions)}")
    print("JSON saved to outputs/redaction.json")
    print("Image saved to outputs/detections.jpg")


if __name__ == "__main__":
    main()