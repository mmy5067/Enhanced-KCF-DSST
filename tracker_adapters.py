import time

import numpy as np

from enhanced_tracker import EnhancedKCFDSSTTracker
from tracker import KCFTracker


class BaselineTrackerAdapter:
    def __init__(self):
        self.tracker = KCFTracker(True, True, True)
        self.frame_id = 0
        self.total_time = 0.0

    def init(self, frame, bbox):
        self.tracker.init(bbox, frame)
        self.frame_id = 0
        self.total_time = 0.0

    def update(self, frame):
        start = time.perf_counter()
        bbox = [float(v) for v in self.tracker.update(frame)]
        elapsed = time.perf_counter() - start
        self.total_time += elapsed
        self.frame_id += 1

        scale_factor = float(getattr(self.tracker, "currentScaleFactor", 1.0))
        debug_info = {
            "frame_id": int(self.frame_id),
            "bbox_x": bbox[0],
            "bbox_y": bbox[1],
            "bbox_w": bbox[2],
            "bbox_h": bbox[3],
            "center_x": bbox[0] + bbox[2] / 2.0,
            "center_y": bbox[1] + bbox[3] / 2.0,
            "scale_factor": scale_factor,
            "psr": float("nan"),
            "apce": float("nan"),
            "confidence_state": "normal",
            "state": "normal",
            "peak_value": float("nan"),
            "fps_current": 1.0 / max(elapsed, 1e-9),
            "fps_average": self.frame_id / max(self.total_time, 1e-9),
            "frame_time_ms": elapsed * 1000.0,
            "update_model": True,
            "update_scale": bool(getattr(self.tracker, "_multiscale", False)),
            "lost_streak": 0,
        }
        return bbox, debug_info


class EnhancedTrackerAdapter:
    def __init__(self, config_path=None):
        self.tracker = EnhancedKCFDSSTTracker(config_path=config_path)

    def init(self, frame, bbox):
        self.tracker.init(frame, bbox)

    def update(self, frame):
        return self.tracker.update(frame)


def create_tracker(name, config_path=None):
    tracker_name = str(name).strip().lower()
    if tracker_name == "baseline":
        return BaselineTrackerAdapter()
    if tracker_name == "enhanced":
        return EnhancedTrackerAdapter(config_path=config_path)
    raise ValueError(f"Unsupported tracker: {name}")
