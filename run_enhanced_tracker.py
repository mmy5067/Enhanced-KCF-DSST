import argparse
from pathlib import Path

import cv2

from tracker_adapters import EnhancedTrackerAdapter


def draw_overlay(frame, bbox, debug_info):
    p1 = (int(round(bbox[0])), int(round(bbox[1])))
    p2 = (int(round(bbox[0] + bbox[2])), int(round(bbox[1] + bbox[3])))
    cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)

    lines = [
        f"frame: {debug_info.get('frame_id', 0)}",
        f"state: {debug_info.get('confidence_state', 'normal')}",
        f"psr: {debug_info.get('psr', float('nan')):.2f}",
        f"apce: {debug_info.get('apce', float('nan')):.2f}",
        f"fps: {debug_info.get('fps_current', 0.0):.2f}",
    ]
    y = 30
    for line in lines:
        cv2.putText(frame, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (50, 220, 50), 2)
        y += 28


def main():
    parser = argparse.ArgumentParser(description="Run the enhanced KCF-DSST tracker.")
    parser.add_argument("--video", required=True, help="Path to the input video.")
    parser.add_argument("--output", default="results/enhanced_demo.mp4", help="Output demo video path.")
    parser.add_argument(
        "--config",
        default="configs/default.json",
        help="Path to the enhanced tracker JSON config.",
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Video not found: {video_path}")
        print("请提供有效的视频路径，例如: conda run -n cftracker python run_enhanced_tracker.py --video car.avi")
        return

    capture = cv2.VideoCapture(str(video_path))
    ok, first_frame = capture.read()
    if not ok or first_frame is None:
        print(f"Unable to read the video: {video_path}")
        capture.release()
        return

    bbox = cv2.selectROI("Select ROI", first_frame, False, False)
    cv2.destroyWindow("Select ROI")
    if bbox[2] <= 0 or bbox[3] <= 0:
        print("ROI selection was cancelled.")
        capture.release()
        return

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(capture.get(cv2.CAP_PROP_FPS), 1.0),
        (first_frame.shape[1], first_frame.shape[0]),
    )

    tracker = EnhancedTrackerAdapter(config_path=args.config)
    tracker.init(first_frame, bbox)

    frame_id = 0
    fps_values = []

    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break

        bbox, debug_info = tracker.update(frame)
        fps_values.append(debug_info.get("fps_current", 0.0))
        draw_overlay(frame, bbox, debug_info)

        writer.write(frame)
        cv2.imshow("Enhanced Tracking", frame)
        frame_id += 1

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    capture.release()
    writer.release()
    cv2.destroyAllWindows()

    avg_fps = sum(fps_values) / max(len(fps_values), 1)
    print(f"Processed frames: {frame_id}")
    print(f"Average FPS: {avg_fps:.2f}")
    print(f"Demo saved to: {output_path}")


if __name__ == "__main__":
    main()
