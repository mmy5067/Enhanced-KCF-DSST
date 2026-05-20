import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tracker_adapters import create_tracker


def parse_bbox(text):
    values = [float(v.strip()) for v in text.split(",")]
    if len(values) != 4:
        raise ValueError("BBox must have 4 comma-separated values: x,y,w,h")
    if values[2] <= 0 or values[3] <= 0:
        raise ValueError("BBox width/height must be positive.")
    return values


def load_bbox_file(path):
    bbox_path = Path(path)
    with bbox_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if "first_bbox" not in data or "last_bbox" not in data:
        raise ValueError("BBox file must contain first_bbox and last_bbox.")

    first_bbox = [float(v) for v in data["first_bbox"]]
    last_bbox = [float(v) for v in data["last_bbox"]]
    if len(first_bbox) != 4 or len(last_bbox) != 4:
        raise ValueError("first_bbox and last_bbox must each contain 4 values.")
    return first_bbox, last_bbox


def load_video_frames(video_path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return [], 0.0

    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        frames.append(frame)
    capture.release()
    return frames, fps


def select_bbox(title, frame):
    bbox = cv2.selectROI(title, frame, False, False)
    cv2.destroyWindow(title)
    if bbox[2] <= 0 or bbox[3] <= 0:
        raise RuntimeError(f"ROI selection cancelled for: {title}")
    return [float(v) for v in bbox]


def interpolate_bbox(first_bbox, last_bbox, index, total_frames):
    if total_frames <= 1:
        return [float(v) for v in first_bbox]
    alpha = index / float(total_frames - 1)
    # 这里的 pseudo ground truth 只由第一帧和最后一帧线性插值得到，
    # 目的是快速观察 bbox 位置与尺度的整体趋势，不替代标准 benchmark 标注。
    return [
        float((1.0 - alpha) * first_bbox[i] + alpha * last_bbox[i])
        for i in range(4)
    ]


def bbox_center(bbox):
    return bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0


def compute_iou(box_a, box_b):
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    union = aw * ah + bw * bh - intersection
    if union <= 0:
        return 0.0
    return float(intersection / union)


def make_initial_debug_info(bbox):
    cx, cy = bbox_center(bbox)
    return {
        "frame_id": 0,
        "bbox_x": bbox[0],
        "bbox_y": bbox[1],
        "bbox_w": bbox[2],
        "bbox_h": bbox[3],
        "center_x": cx,
        "center_y": cy,
        "scale_factor": 1.0,
        "psr": float("nan"),
        "apce": float("nan"),
        "confidence_state": "normal",
        "state": "normal",
        "peak_value": float("nan"),
        "scale_peak_value": float("nan"),
        "fps_current": 0.0,
        "fps_average": 0.0,
        "frame_time_ms": 0.0,
        "update_model": False,
        "update_scale": False,
        "lost_streak": 0,
    }


def build_row(frame_id, pred_bbox, gt_bbox, debug_info):
    pred_cx, pred_cy = bbox_center(pred_bbox)
    gt_cx, gt_cy = bbox_center(gt_bbox)
    center_error = math.hypot(pred_cx - gt_cx, pred_cy - gt_cy)

    pred_area = pred_bbox[2] * pred_bbox[3]
    gt_area = gt_bbox[2] * gt_bbox[3]
    width_error_ratio = abs(pred_bbox[2] - gt_bbox[2]) / max(gt_bbox[2], 1e-6)
    height_error_ratio = abs(pred_bbox[3] - gt_bbox[3]) / max(gt_bbox[3], 1e-6)
    area_error_ratio = abs(pred_area - gt_area) / max(gt_area, 1e-6)
    iou = compute_iou(pred_bbox, gt_bbox)

    row = {
        "frame_id": frame_id,
        "pred_x": pred_bbox[0],
        "pred_y": pred_bbox[1],
        "pred_w": pred_bbox[2],
        "pred_h": pred_bbox[3],
        "gt_x": gt_bbox[0],
        "gt_y": gt_bbox[1],
        "gt_w": gt_bbox[2],
        "gt_h": gt_bbox[3],
        "pred_center_x": pred_cx,
        "pred_center_y": pred_cy,
        "gt_center_x": gt_cx,
        "gt_center_y": gt_cy,
        "center_error": center_error,
        "width_error_ratio": width_error_ratio,
        "height_error_ratio": height_error_ratio,
        "area_error_ratio": area_error_ratio,
        "iou": iou,
    }
    row.update(debug_info)
    return row


def write_csv(rows, csv_path):
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_summary(summary, summary_path):
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def plot_bbox_compare(rows, save_path):
    frames = [row["frame_id"] for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    series = [
        ("pred_x", "gt_x", "bbox x"),
        ("pred_y", "gt_y", "bbox y"),
        ("pred_w", "gt_w", "bbox width"),
        ("pred_h", "gt_h", "bbox height"),
    ]
    for ax, (pred_key, gt_key, title) in zip(axes.flatten(), series):
        ax.plot(frames, [row[pred_key] for row in rows], label="pred", color="green")
        ax.plot(frames, [row[gt_key] for row in rows], label="pseudo gt", color="blue")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_scale_compare(rows, save_path):
    frames = [row["frame_id"] for row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(frames, [row["pred_w"] for row in rows], label="pred_w", color="green")
    axes[0].plot(frames, [row["gt_w"] for row in rows], label="gt_w", color="blue")
    axes[0].set_title("Width Comparison")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(frames, [row["pred_h"] for row in rows], label="pred_h", color="green")
    axes[1].plot(frames, [row["gt_h"] for row in rows], label="gt_h", color="blue")
    axes[1].set_title("Height Comparison")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_single_curve(rows, key, title, ylabel, save_path, color):
    frames = [row["frame_id"] for row in rows]
    values = [row[key] for row in rows]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(frames, values, color=color)
    ax.set_title(title)
    ax.set_xlabel("frame")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_confidence_curve(rows, save_path):
    frames = [row["frame_id"] for row in rows]
    psr_values = [row["psr"] for row in rows]
    apce_values = [row["apce"] for row in rows]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(frames, psr_values, color="darkorange")
    axes[0].set_title("PSR Curve")
    axes[0].set_ylabel("PSR")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(frames, apce_values, color="purple")
    axes[1].set_title("APCE Curve")
    axes[1].set_xlabel("frame")
    axes[1].set_ylabel("APCE")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def render_tracking_video(frames, rows, output_path, fps):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(fps, 1.0),
        (width, height),
    )
    for frame, row in zip(frames, rows):
        canvas = frame.copy()

        pred_box = [row["pred_x"], row["pred_y"], row["pred_w"], row["pred_h"]]
        gt_box = [row["gt_x"], row["gt_y"], row["gt_w"], row["gt_h"]]

        p1 = (int(round(pred_box[0])), int(round(pred_box[1])))
        p2 = (int(round(pred_box[0] + pred_box[2])), int(round(pred_box[1] + pred_box[3])))
        g1 = (int(round(gt_box[0])), int(round(gt_box[1])))
        g2 = (int(round(gt_box[0] + gt_box[2])), int(round(gt_box[1] + gt_box[3])))

        cv2.rectangle(canvas, p1, p2, (0, 255, 0), 2)
        cv2.rectangle(canvas, g1, g2, (255, 0, 0), 2)

        lines = [
            f"frame: {row['frame_id']}",
            f"state: {row.get('confidence_state', 'normal')}",
            f"psr: {row.get('psr', float('nan')):.2f}",
            f"apce: {row.get('apce', float('nan')):.2f}",
            f"fps: {row.get('fps_current', 0.0):.2f}",
        ]
        y = 28
        for line in lines:
            cv2.putText(canvas, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 230, 40), 2)
            y += 28

        writer.write(canvas)
    writer.release()


def summarize(rows, total_time, tracker_name, video_path):
    center_errors = np.array([row["center_error"] for row in rows], dtype=np.float64)
    width_error_ratio = np.array([row["width_error_ratio"] for row in rows], dtype=np.float64)
    height_error_ratio = np.array([row["height_error_ratio"] for row in rows], dtype=np.float64)
    area_error_ratio = np.array([row["area_error_ratio"] for row in rows], dtype=np.float64)
    iou_values = np.array([row["iou"] for row in rows], dtype=np.float64)

    state_values = [row.get("confidence_state", "normal") for row in rows]
    update_model_values = np.array([1.0 if row.get("update_model") else 0.0 for row in rows], dtype=np.float64)
    update_scale_values = np.array([1.0 if row.get("update_scale") else 0.0 for row in rows], dtype=np.float64)
    lost_streak_values = np.array([row.get("lost_streak", 0) for row in rows], dtype=np.int32)
    frame_time_values = np.array([row.get("frame_time_ms", 0.0) for row in rows], dtype=np.float64)

    summary = {
        "tracker": tracker_name,
        "video": str(video_path),
        "total_frames": int(len(rows)),
        "total_time": float(total_time),
        "fps": float(len(rows) / max(total_time, 1e-9)),
        "avg_frame_time_ms": float(np.mean(frame_time_values)),
        "avg_center_error": float(np.mean(center_errors)),
        "final_center_error": float(center_errors[-1]),
        "max_center_error": float(np.max(center_errors)),
        "avg_width_error_ratio": float(np.mean(width_error_ratio)),
        "avg_height_error_ratio": float(np.mean(height_error_ratio)),
        "avg_area_error_ratio": float(np.mean(area_error_ratio)),
        "final_width_error_ratio": float(width_error_ratio[-1]),
        "final_height_error_ratio": float(height_error_ratio[-1]),
        "final_area_error_ratio": float(area_error_ratio[-1]),
        "avg_iou": float(np.mean(iou_values)),
        "final_iou": float(iou_values[-1]),
        "success_rate_iou_0_5": float(np.mean(iou_values >= 0.5)),
        "success_rate_iou_0_3": float(np.mean(iou_values >= 0.3)),
        "num_occluded_frames": int(sum(state == "occluded" for state in state_values)),
        "num_uncertain_frames": int(sum(state == "uncertain" for state in state_values)),
        "num_normal_frames": int(sum(state == "normal" for state in state_values)),
        "longest_lost_streak": int(np.max(lost_streak_values)),
        "model_update_ratio": float(np.mean(update_model_values)),
        "scale_update_ratio": float(np.mean(update_scale_values)),
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Quick pseudo-GT evaluation for KCF-DSST trackers.")
    parser.add_argument("--video", required=True, help="Path to the input video.")
    parser.add_argument("--tracker", default="enhanced", choices=["baseline", "enhanced"])
    parser.add_argument("--save_dir", required=True, help="Directory used to save outputs.")
    parser.add_argument("--first_bbox", default=None, help="Optional first frame bbox: x,y,w,h")
    parser.add_argument("--last_bbox", default=None, help="Optional last frame bbox: x,y,w,h")
    parser.add_argument(
        "--bbox_file",
        default=None,
        help="Optional JSON file produced by select_first_last_bbox.py.",
    )
    parser.add_argument("--config", default="configs/default.json", help="Enhanced tracker JSON config.")
    parser.add_argument("--display", action="store_true", help="Display frames during evaluation.")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Video not found: {video_path}")
        print("请提供有效的视频路径，例如: conda run -n cftracker python eval_first_last_bbox.py --video car.avi --tracker enhanced --save_dir results/car_enhanced")
        return

    frames, fps = load_video_frames(video_path)
    if not frames:
        print(f"Unable to read video frames from: {video_path}")
        return

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.bbox_file:
        first_bbox, last_bbox = load_bbox_file(args.bbox_file)
    elif args.first_bbox:
        if not args.last_bbox:
            raise ValueError("--last_bbox is required when --first_bbox is provided.")
        first_bbox = parse_bbox(args.first_bbox)
        last_bbox = parse_bbox(args.last_bbox)
    else:
        first_bbox = select_bbox("Select First Frame ROI", frames[0])
        last_bbox = select_bbox("Select Last Frame ROI", frames[-1])
    cv2.destroyAllWindows()

    pseudo_gt = [
        interpolate_bbox(first_bbox, last_bbox, frame_id, len(frames))
        for frame_id in range(len(frames))
    ]

    tracker = create_tracker(args.tracker, config_path=args.config)
    tracker.init(frames[0], first_bbox)

    rows = []
    initial_debug = make_initial_debug_info(first_bbox)
    rows.append(build_row(0, [float(v) for v in first_bbox], pseudo_gt[0], initial_debug))

    total_start = time.perf_counter()
    for frame_id in range(1, len(frames)):
        pred_bbox, debug_info = tracker.update(frames[frame_id])
        row = build_row(frame_id, pred_bbox, pseudo_gt[frame_id], debug_info)
        rows.append(row)

        if args.display:
            canvas = frames[frame_id].copy()
            p1 = (int(round(pred_bbox[0])), int(round(pred_bbox[1])))
            p2 = (int(round(pred_bbox[0] + pred_bbox[2])), int(round(pred_bbox[1] + pred_bbox[3])))
            cv2.rectangle(canvas, p1, p2, (0, 255, 0), 2)
            cv2.imshow("Evaluation", canvas)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    total_time = time.perf_counter() - total_start
    cv2.destroyAllWindows()

    summary = summarize(rows, total_time, args.tracker, video_path)
    write_csv(rows, save_dir / "per_frame_results.csv")
    save_summary(summary, save_dir / "summary.json")
    render_tracking_video(frames[: len(rows)], rows, save_dir / "tracking_result.mp4", fps)
    plot_bbox_compare(rows, save_dir / "bbox_compare.png")
    plot_scale_compare(rows, save_dir / "scale_compare.png")
    plot_single_curve(rows, "center_error", "Center Error Curve", "error", save_dir / "center_error.png", "red")
    plot_single_curve(rows, "iou", "IoU Curve", "IoU", save_dir / "iou_curve.png", "teal")
    plot_confidence_curve(rows, save_dir / "confidence_curve.png")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Results saved to: {save_dir}")


if __name__ == "__main__":
    main()
