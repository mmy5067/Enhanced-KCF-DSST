import argparse
import json
from pathlib import Path

import cv2


def select_bbox(title, frame):
    bbox = cv2.selectROI(title, frame, False, False)
    cv2.destroyWindow(title)
    if bbox[2] <= 0 or bbox[3] <= 0:
        raise RuntimeError(f"ROI selection cancelled for: {title}")
    return [float(v) for v in bbox]


def load_first_last_frames(video_path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    ok, first_frame = capture.read()
    if not ok or first_frame is None:
        capture.release()
        raise RuntimeError(f"Unable to read first frame: {video_path}")

    last_frame = first_frame.copy()
    frame_count = 1
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        last_frame = frame
        frame_count += 1

    capture.release()
    return first_frame, last_frame, frame_count


def main():
    parser = argparse.ArgumentParser(
        description="Select first/last frame bounding boxes and save them to a JSON file."
    )
    parser.add_argument("--video", required=True, help="Path to the input video.")
    parser.add_argument(
        "--output",
        default="results/selected_bboxes.json",
        help="Path to the output bbox JSON file.",
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Video not found: {video_path}")
        print(
            "请提供有效的视频路径，例如: conda run -n cftracker python select_first_last_bbox.py --video car.avi"
        )
        return

    try:
        first_frame, last_frame, frame_count = load_first_last_frames(video_path)
        first_bbox = select_bbox("Select First Frame ROI", first_frame)
        last_bbox = select_bbox("Select Last Frame ROI", last_frame)
    except RuntimeError as exc:
        cv2.destroyAllWindows()
        print(str(exc))
        return

    cv2.destroyAllWindows()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "video": str(video_path),
        "total_frames": int(frame_count),
        "first_bbox": first_bbox,
        "last_bbox": last_bbox,
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"Saved bbox annotations to: {output_path}")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
