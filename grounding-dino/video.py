import cv2
import json
import time

from pathlib import Path
from PIL import Image


# ============================================================
# BOUNDING BOX VISUALIZATION
# ============================================================

def draw_video_detections(frame, regions):

    for region in regions:

        xmin, ymin, xmax, ymax = region["bbox"]

        label = region["label"]
        score = region["score"]

        # Draw bounding box
        cv2.rectangle(
            frame,
            (xmin, ymin),
            (xmax - 1, ymax - 1),
            (0, 0, 255),
            2
        )

        # Draw label
        text = f"{label}: {score:.2f}"

        cv2.putText(
            frame,
            text,
            (xmin, max(20, ymin - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    return frame


# ============================================================
# VIDEO PROCESSING
# ============================================================

def process_video(video_path, prompt, processor, model,
                  detect_objects, process_detections,
                  box_threshold, text_threshold,
                  output_dir, frame_stride=1, visualize=False):

    if frame_stride < 1:
        raise ValueError("Frame stride must be >= 1")

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Validate input
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    # Open video
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video: {video_path}")

    writer = None

    try:

        # Video metadata
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Video backend: {cap.getBackendName()}")
        print(f"Resolution: {width} x {height}")
        print(f"FPS: {fps}")
        print(f"Total frames: {frame_count}")
        print(f"Frame stride: {frame_stride}")
        print(f"Visualization: {visualize}")

        if visualize and (output_dir / "detections.mp4").resolve() == video_path.resolve():
            raise ValueError("Output video must not overwrite the input video")

        # Initialize output video
        if visualize:

            if fps <= 0 or width <= 0 or height <= 0:
                raise RuntimeError("Invalid video metadata")

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(
                str(output_dir / "detections.mp4"),
                fourcc,
                fps,
                (width, height)
            )

            if not writer.isOpened():
                raise RuntimeError("Cannot create output video")

        # Redaction plan
        redaction_plan = {
            "video": str(video_path),
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "prompt": prompt,
            "frame_stride": frame_stride,
            "bbox_format": "xyxy",
            "coordinate_space": "pixels",
            "frames": []
        }

        # Initialization
        frame_id = 0
        inference_count = 0

        last_regions = []
        last_detection_frame = None

        start_time = time.perf_counter()

        # Process frames
        while True:

            success, frame = cap.read()

            if not success:
                break

            # ================================================
            # GROUNDING DINO INFERENCE
            # ================================================

            if frame_id % frame_stride == 0:

                image = Image.fromarray(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                )

                detections = detect_objects(
                    image,
                    prompt,
                    processor,
                    model,
                    box_threshold,
                    text_threshold
                )

                last_regions = process_detections(
                    detections,
                    image.width,
                    image.height
                )

                last_detection_frame = frame_id
                inference_count += 1

                source = "dino"

            # ================================================
            # REUSE PREVIOUS DETECTIONS
            # ================================================

            else:

                source = "reused"

            regions = last_regions

            # Store detections
            redaction_plan["frames"].append({
                "frame_id": frame_id,
                "source": source,
                "detection_frame": last_detection_frame,
                "regions": regions
            })

            # Draw bounding boxes and save frame
            if visualize:

                annotated_frame = draw_video_detections(
                    frame.copy(),
                    regions
                )

                # Indicate how boxes were obtained
                cv2.putText(
                    annotated_frame,
                    f"Frame {frame_id} | {source.upper()}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                writer.write(annotated_frame)

            # Print progress only when DINO runs
            if source == "dino":

                print(
                    f"Frame {frame_id + 1}/{frame_count} "
                    f"- {len(regions)} detections "
                    f"- DINO"
                )

            frame_id += 1

        if frame_id == 0:
            raise RuntimeError(f"No frames decoded: {video_path}")

        # Actual number of processed frames
        redaction_plan["frame_count"] = frame_id
        redaction_plan["inference_count"] = inference_count

    finally:

        cap.release()

        if writer is not None:
            writer.release()

    # Execution time
    elapsed_time = time.perf_counter() - start_time

    # Save JSON
    output_path = output_dir / "redaction.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(redaction_plan, file, indent=4)

    # Performance summary
    print("\n========== PERFORMANCE ==========")

    print(f"Processed frames: {frame_id}")
    print(f"DINO inferences: {inference_count}")
    print(f"Reused frames: {frame_id - inference_count}")
    print(f"Processing time: {elapsed_time:.2f} seconds")

    if frame_id > 0 and elapsed_time > 0:

        print(
            f"Average time per frame: "
            f"{elapsed_time / frame_id:.3f} seconds"
        )

        print(
            f"Processing FPS: "
            f"{frame_id / elapsed_time:.2f}"
        )

        print(
            f"Inference reduction: "
            f"{100 * (1 - inference_count / frame_id):.2f}%"
        )

    print("\n========== OUTPUTS ==========")

    print(f"JSON: {output_path}")

    if visualize:
        print(f"Video: {output_dir / 'detections.mp4'}")
