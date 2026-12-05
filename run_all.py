"""Batch-process every cleaned camera using SAHI and the traffic-density database.

Run with Python 3.14 from the traffic_density folder:
    python run_all.py --weights yolo26m.pt
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

from dataset import annotations, cache, count_dataset, discover, fingerprint, report
from regions import REGION_NAMES, load_labelme_regions, on_sidewalk


ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGES = ROOT.parent / "cctv_cleaner" / "automatic_results" / "cleaned_dataset" / "images"
DEFAULT_LABELS = ROOT.parent / "Data" / "Labelme workflow" / "drafts"
DEFAULT_DB = ROOT / "traffic_density.sqlite3"


def make_sahi_detector(weights, confidence, device, slice_size, overlap):
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction

    detector = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(weights),
        confidence_threshold=confidence,
        device=device,
    )

    def detect(image):
        result = get_sliced_prediction(
            image,
            detector,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=overlap,
            overlap_width_ratio=overlap,
            postprocess_type="GREEDYNMM",
            postprocess_match_metric="IOS",
            postprocess_match_threshold=0.5,
            verbose=0,
        )
        output = []
        for prediction in result.object_prediction_list:
            name = prediction.category.name
            # Traffic-density classes use the same broad groups as the app.
            if name not in {"car", "motorcycle", "bus", "truck", "person", "bicycle"}:
                continue
            if name in {"bus", "truck"}:
                name = "car"
            box = prediction.bbox.to_xyxy()
            output.append({
                "name": name,
                "conf": float(prediction.score.value),
                "box": [float(value) for value in box],
                "region_box": [float(value) for value in box],
                "riders": 0,
                "source": "sahi",
            })
        return output

    return detect


def scan_frame(image, annotation, detector):
    # dataset.inspect_frame has already opened and converted the source image.
    image = image.convert("RGB")
    json_path, _, json_signature = annotation
    mask = load_labelme_regions(json_path, json_signature, image.size)
    sidewalk = load_labelme_regions(json_path, json_signature, image.size, sidewalk=True)
    has_sidewalk = bool(sidewalk.any())
    detections = []
    for detection in detector(image):
        if detection["name"] == "person":
            raw_region = REGION_NAMES[__import__("regions").point_region(detection, mask)]
            in_pedestrian_area = on_sidewalk(detection, sidewalk) if has_sidewalk else raw_region == "background"
            region = "sidewalk" if in_pedestrian_area else raw_region
            detections.append({
                **detection,
                "region": region,
                "raw_region": raw_region,
                "pedestrian_area": in_pedestrian_area,
            })
        else:
            region = REGION_NAMES[__import__("regions").point_region(detection, mask, vehicle=True)]
            detections.append({**detection, "region": region})
    from dataset import frame_counts
    return {"detections": detections, "counts": frame_counts(detections, True)}


def main():
    parser = argparse.ArgumentParser(description="Process all cleaned CCTV images with SAHI.")
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output", type=Path, default=ROOT / "traffic_density_all.csv")
    parser.add_argument("--device", default="cuda:0", help="cuda:0, cpu, or auto")
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--slice-size", type=int, default=320)
    parser.add_argument("--overlap", type=float, default=0.25)
    args = parser.parse_args()
    images = args.images.expanduser().resolve()
    labels_root = args.labels.expanduser().resolve()
    weights = args.weights.expanduser().resolve()
    if not images.is_dir():
        raise SystemExit(f"Image folder not found: {images}")
    if not weights.is_file():
        raise SystemExit(f"Weights file not found: {weights}")

    device = args.device
    if device == "auto":
        import torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cameras = discover(images)
    labels, problems = annotations(labels_root, cameras)
    print(f"Found {sum(map(len, cameras.values())):,} images across {len(cameras)} cameras.")
    if problems:
        print(f"Skipping {len(problems)} cameras without valid LabelMe annotations.")
        for camera, issue in problems.items():
            print(f"  {camera}: {issue}")
    settings = {
        "pipeline": "sahi",
        "region_assignment": "hybrid_box_overlap_v1",
        "pedestrian_region_counts": "v1",
        "motorcycle_weight": 0.5,
        "background_sidewalk_fallback": True,
        "slice_size": args.slice_size,
        "overlap": args.overlap,
        "confidence": args.confidence,
        "device": device,
        "weights": (str(weights), fingerprint(weights)),
    }
    detect = make_sahi_detector(weights, args.confidence, device, args.slice_size, args.overlap)
    with cache(args.database.expanduser().resolve()) as db:
        total = sum(len(paths) for camera, paths in cameras.items() if camera in labels)
        completed = 0

        def progress():
            nonlocal completed
            completed += 1
            if completed % 100 == 0 or completed == total:
                print(f"Processed {completed:,}/{total:,}", flush=True)

        errors = {}
        for camera, paths in cameras.items():
            if camera not in labels:
                continue
            camera_errors = count_dataset(
                db, images, {camera: paths}, labels,
                settings,
                detect,
                progress,
            )
            for camera_id, items in camera_errors.items():
                errors.setdefault(camera_id, []).extend(items)
        rows = report(db, images, cameras, labels, settings)
        if rows:
            output = args.output.expanduser().resolve()
            pd.DataFrame(rows).to_csv(output, index=False, encoding="utf-8-sig")
            print(f"CSV: {output}")
    print(f"Finished. Database: {args.database.resolve()}")
    if errors:
        print(f"Frames with errors: {sum(len(items) for items in errors.values())}")


if __name__ == "__main__":
    main()
