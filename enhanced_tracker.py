import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

import fhog
from tracker import (
    KCFTracker,
    complexDivisionReal,
    complexMultiplication,
    extractImage,
    fftd,
    real,
    subwindow,
)


@dataclass
class EnhancedTrackerConfig:
    use_hog: bool = True
    fixed_window: bool = True
    multi_scale: bool = True
    fast_mode: bool = True

    padding: float = 2.5
    output_sigma_factor: float = 0.125
    template_size: int = 96
    interp_factor: float = 0.012
    sigma: float = 0.6
    cell_size: int = 4
    lambda_reg: float = 0.0001

    psr_track_threshold: float = 5.0
    psr_update_threshold: float = 8.0
    apce_track_threshold: float = 12.0
    apce_update_threshold: float = 25.0
    uncertain_model_lr_scale: float = 0.2
    lost_to_lost_frames: int = 3

    motion_history: int = 6
    center_history: int = 12
    use_redetection: bool = True
    redetect_expand: float = 1.6
    redetect_scales: list = field(default_factory=lambda: [1.6, 2.0])
    redetect_offset_ratio: float = 0.35
    max_redetect_centers: int = 5

    scale_padding: float = 1.0
    scale_step: float = 1.05
    scale_sigma_factor: float = 0.25
    n_scales: int = 33
    scale_lr: float = 0.025
    scale_max_area: int = 512
    scale_lambda: float = 0.01
    scale_smooth_alpha: float = 0.65
    scale_change_penalty: float = 0.985

    def to_dict(self):
        return asdict(self)


def load_config(config_path=None, overrides=None):
    config = EnhancedTrackerConfig()
    if config_path:
        path = Path(config_path)
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for key, value in data.items():
            if hasattr(config, key):
                setattr(config, key, value)
    if overrides:
        for key, value in overrides.items():
            if hasattr(config, key):
                setattr(config, key, value)
    return config


class EnhancedKCFDSSTTracker(KCFTracker):
    def __init__(self, config_path=None, config=None, **overrides):
        merged_config = load_config(config_path=config_path, overrides=overrides)
        if config is not None:
            for key, value in config.items():
                if hasattr(merged_config, key):
                    setattr(merged_config, key, value)
        self.config = merged_config

        super().__init__(
            hog=self.config.use_hog,
            fixed_window=self.config.fixed_window,
            multi_scale=self.config.multi_scale,
        )

        self.lambdar = self.config.lambda_reg
        self.padding = self.config.padding
        self.output_sigma_factor = self.config.output_sigma_factor
        self.template_size = self.config.template_size
        self.interp_factor = self.config.interp_factor
        self.sigma = self.config.sigma
        self.cell_size = self.config.cell_size

        if self._multiscale:
            self.scale_padding = self.config.scale_padding
            self.scale_step = self.config.scale_step
            self.scale_sigma_factor = self.config.scale_sigma_factor
            self.n_scales = self.config.n_scales
            self.scale_lr = self.config.scale_lr
            self.scale_max_area = self.config.scale_max_area
            self.scale_lambda = self.config.scale_lambda

        self.base_interp_factor = self.interp_factor
        self.base_scale_lr = self.scale_lr
        self.scale_penalty_vec = None

        self.frame_id = -1
        self.total_time = 0.0
        self.frame_times = []
        self.center_history = []
        self.velocity_history = []
        self.confidence_state = "normal"
        self.lost_streak = 0
        self.last_debug_info = {}
        self.last_response = None
        self.last_scale_response = None

    def init(self, frame_or_roi, bbox_or_frame):
        if isinstance(frame_or_roi, np.ndarray):
            image = frame_or_roi
            roi = bbox_or_frame
        else:
            roi = frame_or_roi
            image = bbox_or_frame

        super().init(roi, image)
        self.scale_penalty_vec = self._build_scale_penalty_vector()
        self.frame_id = 0
        self.total_time = 0.0
        self.frame_times = []
        self.center_history = []
        self.velocity_history = []
        self.confidence_state = "normal"
        self.lost_streak = 0
        self.last_debug_info = {}
        self.last_response = None
        self.last_scale_response = None
        self._push_center_history(self._get_center())

    def detect(self, z, x):
        k = self.gaussianCorrelation(x, z)
        # 相关滤波把“平移匹配”放到频域里做，FFT 可以显著降低每帧搜索的成本，
        # 这是 KCF/DSST 在保持较高 FPS 时依然实用的核心原因之一。
        response = real(fftd(complexMultiplication(self._alphaf, fftd(k)), True))

        _, peak_value, _, peak_xy = cv2.minMaxLoc(response)
        peak = [float(peak_xy[0]), float(peak_xy[1])]

        if 0 < peak_xy[0] < response.shape[1] - 1:
            peak[0] += self.subPixelPeak(
                response[peak_xy[1], peak_xy[0] - 1],
                peak_value,
                response[peak_xy[1], peak_xy[0] + 1],
            )
        if 0 < peak_xy[1] < response.shape[0] - 1:
            peak[1] += self.subPixelPeak(
                response[peak_xy[1] - 1, peak_xy[0]],
                peak_value,
                response[peak_xy[1] + 1, peak_xy[0]],
            )

        peak[0] -= response.shape[1] / 2.0
        peak[1] -= response.shape[0] / 2.0

        psr = self._compute_psr(response, peak_xy)
        apce = self._compute_apce(response, peak_value)
        return peak, float(peak_value), response, psr, apce

    def get_scale_sample(self, image):
        xsf = None
        cx, cy = self._get_center()

        for i in range(self.n_scales):
            patch_width = max(
                2, int(round(self.base_width * self.scaleFactors[i] * self.currentScaleFactor))
            )
            patch_height = max(
                2, int(round(self.base_height * self.scaleFactors[i] * self.currentScaleFactor))
            )
            window = [
                int(round(cx - patch_width / 2.0)),
                int(round(cy - patch_height / 2.0)),
                patch_width,
                patch_height,
            ]
            im_patch = subwindow(image, window, cv2.BORDER_REPLICATE)
            if im_patch.size == 0:
                im_patch = extractImage(image, cx, cy, patch_width, patch_height)
            if im_patch.size == 0:
                im_patch = np.zeros((patch_height, patch_width, 3), dtype=image.dtype)

            interpolation = cv2.INTER_LINEAR
            if self.scale_model_width > im_patch.shape[1]:
                interpolation = cv2.INTER_CUBIC
            im_patch_resized = cv2.resize(
                im_patch,
                (self.scale_model_width, self.scale_model_height),
                interpolation=interpolation,
            )

            mapp = {"sizeX": 0, "sizeY": 0, "numFeatures": 0, "map": 0}
            mapp = fhog.getFeatureMaps(im_patch_resized, self.cell_size, mapp)
            mapp = fhog.normalizeAndTruncate(mapp, 0.2)
            mapp = fhog.PCAFeatureMaps(mapp)

            if i == 0:
                total_size = mapp["numFeatures"] * mapp["sizeX"] * mapp["sizeY"]
                xsf = np.zeros((total_size, self.n_scales), np.float32)

            features_map = mapp["map"].reshape((total_size, 1))
            xsf[:, i] = (self.s_hann[0][i] * features_map[:, 0]).astype(np.float32)

        return fftd(xsf, False, True)

    def detect_scale(self, image):
        xsf = self.get_scale_sample(image)
        add_temp = cv2.reduce(complexMultiplication(self.sf_num, xsf), 0, cv2.REDUCE_SUM)
        scale_response = cv2.idft(
            complexDivisionReal(add_temp, (self.sf_den + self.scale_lambda)),
            None,
            cv2.DFT_REAL_OUTPUT,
        ).reshape(-1)

        if self.scale_penalty_vec is not None and scale_response.size == self.scale_penalty_vec.size:
            scale_response = scale_response * self.scale_penalty_vec

        scale_index = int(np.argmax(scale_response))
        return scale_index, float(scale_response[scale_index]), scale_response

    def update(self, image):
        start = time.perf_counter()
        self.frame_id += 1

        self._sanitize_roi(image)
        current_center = self._get_center()
        predicted_center = self._predict_center()

        search_center = predicted_center if self.lost_streak > 0 else current_center
        primary = self._evaluate_candidate(image, search_center, 1.0)
        best = primary

        state = self._state_from_metrics(primary["psr"], primary["apce"])
        if state not in ("normal", "uncertain") and self.config.use_redetection:
            redetected = self._run_redetection(image, predicted_center)
            if redetected is not None and redetected["score"] > primary["score"]:
                best = redetected
            state = self._state_from_metrics(best["psr"], best["apce"])

        update_model = False
        update_scale = False
        scale_peak_value = float("nan")
        scale_response = None

        if state in ("normal", "uncertain"):
            self.lost_streak = 0
            self._roi = best["roi"]
            self._sanitize_roi(image)

            scale_peak_value, scale_response, update_scale = self._update_scale_if_needed(image, state)
            update_model = self._update_translation_model_if_needed(image, state)
        else:
            self.lost_streak += 1
            state = "lost" if self.lost_streak >= self.config.lost_to_lost_frames else "occluded"
            self._set_center(predicted_center)
            self._sanitize_roi(image)

        self.confidence_state = state
        self.last_response = best["response"]
        self.last_scale_response = scale_response
        self._push_center_history(self._get_center())

        elapsed = time.perf_counter() - start
        self.total_time += elapsed
        self.frame_times.append(elapsed)
        fps_current = 1.0 / max(elapsed, 1e-9)

        bbox = [float(v) for v in self._roi]
        center_x, center_y = self._get_center()
        debug_info = {
            "frame_id": int(self.frame_id),
            "bbox_x": bbox[0],
            "bbox_y": bbox[1],
            "bbox_w": bbox[2],
            "bbox_h": bbox[3],
            "center_x": center_x,
            "center_y": center_y,
            "scale_factor": float(self.currentScaleFactor),
            "psr": float(best["psr"]),
            "apce": float(best["apce"]),
            "confidence_state": state,
            "state": state,
            "peak_value": float(best["peak_value"]),
            "scale_peak_value": float(scale_peak_value),
            "fps_current": float(fps_current),
            "fps_average": float(len(self.frame_times) / max(self.total_time, 1e-9)),
            "frame_time_ms": float(elapsed * 1000.0),
            "update_model": bool(update_model),
            "update_scale": bool(update_scale),
            "lost_streak": int(self.lost_streak),
        }
        self.last_debug_info = debug_info
        return bbox, debug_info

    def _evaluate_candidate(self, image, center, scale_adjust):
        roi = [
            center[0] - self._roi[2] / 2.0,
            center[1] - self._roi[3] / 2.0,
            self._roi[2],
            self._roi[3],
        ]
        features = self._get_features_at(image, roi, scale_adjust)
        loc, peak_value, response, psr, apce = self.detect(self._tmpl, features)
        move_scale = self.cell_size * self._scale * self.currentScaleFactor * scale_adjust
        new_center = [center[0] + loc[0] * move_scale, center[1] + loc[1] * move_scale]
        new_roi = [
            new_center[0] - self._roi[2] / 2.0,
            new_center[1] - self._roi[3] / 2.0,
            self._roi[2],
            self._roi[3],
        ]
        return {
            "roi": [float(v) for v in new_roi],
            "center": new_center,
            "peak_value": float(peak_value),
            "response": response,
            "psr": float(psr),
            "apce": float(apce),
            "score": self._confidence_score(psr, apce, peak_value),
        }

    def _run_redetection(self, image, predicted_center):
        search_scales = list(self.config.redetect_scales)
        if self.config.fast_mode:
            search_scales = search_scales[:1]

        radius = max(self._roi[2], self._roi[3]) * self.config.redetect_offset_ratio
        radius *= 1.0 + 0.5 * min(self.lost_streak, 4)

        offsets = [(0.0, 0.0)]
        offsets.extend([(-radius, 0.0), (radius, 0.0), (0.0, -radius), (0.0, radius)])
        if not self.config.fast_mode and self.config.max_redetect_centers > 5:
            offsets.extend([(-radius, -radius), (-radius, radius), (radius, -radius), (radius, radius)])

        offsets = offsets[: self.config.max_redetect_centers]
        best = None
        for scale_adjust in search_scales:
            for dx, dy in offsets:
                center = [predicted_center[0] + dx, predicted_center[1] + dy]
                candidate = self._evaluate_candidate(image, center, scale_adjust)
                if best is None or candidate["score"] > best["score"]:
                    best = candidate
        return best

    def _update_scale_if_needed(self, image, state):
        if not self._multiscale or state not in ("normal", "uncertain"):
            return float("nan"), None, False

        scale_index, scale_peak_value, scale_response = self.detect_scale(image)
        detected_scale = self.currentScaleFactor * self.scaleFactors[scale_index]
        detected_scale = self._clip_scale(detected_scale)
        smoothed_scale = (
            self.config.scale_smooth_alpha * detected_scale
            + (1.0 - self.config.scale_smooth_alpha) * self.currentScaleFactor
        )
        self.currentScaleFactor = self._clip_scale(smoothed_scale)
        self.update_roi()

        update_scale = state == "normal"
        if update_scale:
            # DSST 用一维尺度滤波器在多个候选尺度上做判别。
            # 只有在跟踪置信度可靠时才更新尺度模型，可以减少遮挡阶段的尺度漂移。
            self.train_scale(image)
        return scale_peak_value, scale_response, update_scale

    def _update_translation_model_if_needed(self, image, state):
        if state == "normal":
            learning_rate = self.base_interp_factor
        elif state == "uncertain":
            learning_rate = self.base_interp_factor * self.config.uncertain_model_lr_scale
        else:
            learning_rate = 0.0

        if learning_rate <= 0:
            return False

        # 低置信度时降低甚至暂停模板更新，可以避免把遮挡物写入相关滤波器模型。
        x = self.getFeatures(image, 0, 1.0)
        self.train(x, learning_rate)
        return True

    def _get_features_at(self, image, roi, scale_adjust):
        original_roi = list(self._roi)
        try:
            self._roi = [float(v) for v in roi]
            return self.getFeatures(image, 0, scale_adjust)
        finally:
            self._roi = original_roi

    def _build_scale_penalty_vector(self):
        if not self._multiscale:
            return None
        center = self.n_scales // 2
        distance = np.abs(np.arange(self.n_scales) - center)
        return np.power(self.config.scale_change_penalty, distance).astype(np.float32)

    def _clip_scale(self, scale_value):
        clipped = max(scale_value, self.min_scale_factor)
        if self.max_scale_factor > 0:
            clipped = min(clipped, self.max_scale_factor)
        return float(clipped)

    def _get_center(self):
        return [
            self._roi[0] + self._roi[2] / 2.0,
            self._roi[1] + self._roi[3] / 2.0,
        ]

    def _set_center(self, center):
        self._roi[0] = float(center[0] - self._roi[2] / 2.0)
        self._roi[1] = float(center[1] - self._roi[3] / 2.0)

    def _push_center_history(self, center):
        center = [float(center[0]), float(center[1])]
        if self.center_history:
            velocity = [
                center[0] - self.center_history[-1][0],
                center[1] - self.center_history[-1][1],
            ]
            self.velocity_history.append(velocity)
            self.velocity_history = self.velocity_history[-self.config.motion_history :]
        self.center_history.append(center)
        self.center_history = self.center_history[-self.config.center_history :]

    def _predict_center(self):
        if not self.center_history:
            return self._get_center()
        if not self.velocity_history:
            return self.center_history[-1]
        mean_velocity = np.mean(np.asarray(self.velocity_history, dtype=np.float32), axis=0)
        last_center = self.center_history[-1]
        return [
            float(last_center[0] + mean_velocity[0]),
            float(last_center[1] + mean_velocity[1]),
        ]

    def _sanitize_roi(self, image):
        if self._roi[0] + self._roi[2] <= 0:
            self._roi[0] = -self._roi[2] + 1
        if self._roi[1] + self._roi[3] <= 0:
            self._roi[1] = -self._roi[3] + 1
        if self._roi[0] >= image.shape[1] - 1:
            self._roi[0] = image.shape[1] - 2
        if self._roi[1] >= image.shape[0] - 1:
            self._roi[1] = image.shape[0] - 2
        if self._roi[0] + self._roi[2] <= 0:
            self._roi[0] = -self._roi[2] + 2
        if self._roi[1] + self._roi[3] <= 0:
            self._roi[1] = -self._roi[3] + 2

    def _state_from_metrics(self, psr, apce):
        # PSR/APCE 描述相关响应峰的“尖锐程度”和“集中程度”。
        # 遮挡时响应通常会变平、变散，这两个指标会一起下降，因此可用来判断是否暂停更新。
        if psr >= self.config.psr_update_threshold and apce >= self.config.apce_update_threshold:
            return "normal"
        if psr >= self.config.psr_track_threshold and apce >= self.config.apce_track_threshold:
            return "uncertain"
        return "occluded"

    def _confidence_score(self, psr, apce, peak_value):
        return (
            psr / max(self.config.psr_update_threshold, 1e-6)
            + apce / max(self.config.apce_update_threshold, 1e-6)
            + 0.05 * peak_value
        )

    def _compute_psr(self, response, peak_xy, sidelobe_radius=5):
        mask = np.ones(response.shape, dtype=bool)
        x0 = max(0, peak_xy[0] - sidelobe_radius)
        x1 = min(response.shape[1], peak_xy[0] + sidelobe_radius + 1)
        y0 = max(0, peak_xy[1] - sidelobe_radius)
        y1 = min(response.shape[0], peak_xy[1] + sidelobe_radius + 1)
        mask[y0:y1, x0:x1] = False
        sidelobes = response[mask]
        if sidelobes.size == 0:
            return 0.0
        peak_value = response[peak_xy[1], peak_xy[0]]
        return float((peak_value - np.mean(sidelobes)) / (np.std(sidelobes) + 1e-6))

    def _compute_apce(self, response, peak_value):
        minimum = float(np.min(response))
        denominator = np.mean((response - minimum) ** 2) + 1e-6
        return float(((peak_value - minimum) ** 2) / denominator)
