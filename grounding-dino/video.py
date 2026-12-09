import cv2
import json
import time
from collections import Counter
from pathlib import Path
from PIL import Image
from interpolation import match_regions, interpolate_regions
from scene import SceneDetector
from tracking import create_tracker, initialize_trackers, update_trackers

from tqdm import tqdm


def draw_video_detections(frame, regions):
    for region in regions:
        x1, y1, x2, y2 = region['bbox']
        score = region['score']
        text = region['label'] if score is None else f"{region['label']}: {score:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2-1, y2-1), (0, 0, 255), 2)
        cv2.putText(frame, text, (x1, max(20, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return frame


def process_video(video_path, prompt, processor, model, detect_objects,
                  process_detections, box_threshold, text_threshold, output_dir,
                  frame_stride=1, visualize=False, temporal_method='reuse', match_iou=0.1,
                  scene_detection=False, scene_threshold=0.25):
   
    if frame_stride < 1 or temporal_method not in ('reuse', 'interpolation', 'kcf', 'csrt') or not 0 < match_iou <= 1:
        raise ValueError('Invalid temporal parameters')
    
    video_path, output_dir = Path(video_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
   
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    
    if any((output_dir / name).resolve() == video_path.resolve() for name in ('redaction.json', 'detections.mp4')):
        raise ValueError('Output must not overwrite input')
    
    scene_detector = SceneDetector(scene_threshold) if scene_detection else None
    scene_changes = []
    scene_refreshes = 0
    tracking = temporal_method in ('kcf', 'csrt') and frame_stride > 1
    interpolation = temporal_method == 'interpolation' and frame_stride > 1
    
    if tracking:
        create_tracker(temporal_method)  # Check availability before processing.
    
    cap = cv2.VideoCapture(str(video_path))
    writer = None
    start = time.perf_counter()
    inference_count = 0
    failure_count = 0
    frames = []
    counts = Counter()
    pending = []
    last_regions, last_detection_frame = [], None
    trackers, tracker_failed = [], False
    pbar = None

    try:
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open video: {video_path}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        success, frame = cap.read()
        if not success:
            raise RuntimeError('No frames decoded')
        height, width = frame.shape[:2]
        print(f'Video backend: {cap.getBackendName()} | {width}x{height} | FPS: {fps}')
        print(f'Method: {temporal_method} | Stride: {frame_stride}')
        if visualize:
            if fps <= 0:
                raise RuntimeError('Invalid FPS for visualization')
            writer = cv2.VideoWriter(str(output_dir / 'detections.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError('Cannot create output video')

        def emit(fid, pixels, regions, source, anchor, next_anchor=None):
            entry = {'frame_id': fid, 'source': source, 'detection_frame': anchor, 'regions': regions}
            if next_anchor is not None:
                entry['next_detection_frame'] = next_anchor
            frames.append(entry)
            counts[source] += 1
            if writer is not None:
                annotated = draw_video_detections(pixels.copy(), regions)
                cv2.putText(annotated, f'Frame {fid} | {source.upper()}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                writer.write(annotated)

        fid = 0

        pbar = tqdm(total=total, desc=f"{temporal_method} | Stride {frame_stride}", unit="frame", dynamic_ncols=True)

        while success:
            if frame.shape[:2] != (height, width):
                raise RuntimeError('Variable frame resolution is not supported')
            scheduled = fid % frame_stride == 0
            cut, scene_score = scene_detector.update(frame) if scene_detector else (False, 0.0)
            if cut:
                scene_changes.append({'frame_id': fid, 'score': scene_score})
                scene_refreshes += int(not scheduled)
                print(f'Scene change at frame {fid} (difference: {scene_score:.3f})')
                # Never interpolate between different scenes. Close the old
                # interval using its own last frame, not the new scene.
                if interpolation and pending:
                    end_id, end_pixels = pending.pop()
                    image = Image.fromarray(cv2.cvtColor(final_pixels, cv2.COLOR_BGR2RGB))
                    end_regions = process_detections(detect_objects(image, prompt, processor, model, box_threshold, text_threshold), width, height)
                    inference_count += 1
                    association = match_regions(last_regions, end_regions, match_iou)
                    for pid, pixels in pending:
                        alpha = (pid-last_detection_frame)/(end_id-last_detection_frame)
                        emit(pid, pixels, interpolate_regions(last_regions, end_regions, alpha, association), 'interpolated', last_detection_frame, end_id)
                    emit(end_id, end_pixels, end_regions, 'dino', end_id)
                    pending.clear()
                scheduled = True
            # Detect the final frame as well for interpolation, below at EOF.
            if interpolation and not scheduled:
                pending.append((fid, frame.copy() if visualize else None))
                # Keep only the most recent image when visualization is disabled.
                final_pixels = frame
            else:
                need_detection = scheduled
                if tracking and not scheduled:
                    if tracker_failed:
                        need_detection = True
                    else:
                        regions, ok = update_trackers(frame, trackers)
                        need_detection = not ok
                    if need_detection:
                        failure_count += 1
                if need_detection:
                    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    regions = process_detections(detect_objects(image, prompt, processor, model, box_threshold, text_threshold), width, height)
                    inference_count += 1
                    if interpolation and pending:
                        association = match_regions(last_regions, regions, match_iou)
                        for pid, pixels in pending:
                            alpha = (pid-last_detection_frame)/(fid-last_detection_frame)
                            emit(pid, pixels, interpolate_regions(last_regions, regions, alpha, association), 'interpolated', last_detection_frame, fid)
                        pending.clear()
                    last_regions, last_detection_frame = regions, fid
                    if tracking:
                        trackers, tracker_failed = initialize_trackers(frame, regions, temporal_method)
                    emit(fid, frame, regions, 'dino', fid)

                    pbar.set_postfix(detections=len(regions),inferences=inference_count,refresh=False)

                elif tracking:
                    emit(fid, frame, regions, temporal_method, last_detection_frame)
                else:
                    emit(fid, frame, last_regions, 'reused', last_detection_frame)
            fid += 1
            pbar.update(1)
            success, frame = cap.read()

        if interpolation and pending:
            # Close the final partial interval with one extra DINO inference.
            end_id, end_pixels = pending.pop()
            image = Image.fromarray(cv2.cvtColor(final_pixels, cv2.COLOR_BGR2RGB))
            regions = process_detections(detect_objects(image, prompt, processor, model, box_threshold, text_threshold), width, height)
            inference_count += 1
            association = match_regions(last_regions, regions, match_iou)
            for pid, pixels in pending:
                alpha = (pid-last_detection_frame)/(end_id-last_detection_frame)
                emit(pid, pixels, interpolate_regions(last_regions, regions, alpha, association), 'interpolated', last_detection_frame, end_id)
            emit(end_id, end_pixels, regions, 'dino', end_id)
    finally:
        if pbar is not None:
            pbar.close()

        cap.release()

        if writer is not None:
            writer.release()
    elapsed = time.perf_counter()-start
    plan = {'video': str(video_path), 'width': width, 'height': height, 'fps': fps,
            'frame_count': len(frames), 'prompt': prompt, 'frame_stride': frame_stride,
            'temporal_method': temporal_method, 'bbox_format': 'xyxy', 'coordinate_space': 'pixels',
            'frames': frames, 'inference_count': inference_count, 'tracker_failure_refreshes': failure_count,
            'source_counts': dict(counts)}
    plan['scene_detection'] = scene_detection
    if scene_detection:
        plan.update(scene_threshold=scene_threshold, scene_changes=scene_changes, scene_refreshes=scene_refreshes)
        print(f'Scene changes: {len(scene_changes)} | Off-schedule cut inferences: {scene_refreshes}')
    if interpolation:
        plan['match_iou'] = match_iou
    with (output_dir / 'redaction.json').open('w', encoding='utf-8') as file:
        json.dump(plan, file, indent=4)
    print(f'Processed frames: {len(frames)} | DINO inferences: {inference_count}')
    print(f'Source counts: {dict(counts)} | Tracking failure refreshes: {failure_count}')
    print(f'Processing time: {elapsed:.2f} s | Processing FPS: {len(frames)/max(elapsed, 1e-9):.2f}')
    print(f'Inference reduction: {100*(1-inference_count/len(frames)):.2f}%')
    print(f'JSON: {output_dir / "redaction.json"}')
    if visualize:
        print(f'Video: {output_dir / "detections.mp4"}')
