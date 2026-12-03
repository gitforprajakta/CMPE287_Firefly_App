"""Temporal-continuity measurements for Member 3 videos (pure OpenCV / NumPy).

All functions take frames that are already decoded (see video_oracle.decode_video)
so they can be unit-tested on synthetic clips.

Detectors
---------
* Hard cut ............ consecutive-frame HSV histogram distance + mean abs diff.
* Crossfade / ghost ... a frame F_t that is well explained by a linear blend
                        alpha*F_{t-k} + (1-alpha)*F_{t+k} (0.15 < alpha < 0.85)
                        inside the changing region, with the contrast loss that a
                        blend of two different images produces.  Real motion puts
                        an object at an intermediate *position* (not a blend), so
                        the blend residual stays high; a camera pan keeps edge
                        contrast, so the contrast test rejects it.
* Freeze .............. long runs of near-identical consecutive frames.
* Lighting ............ per-frame Lab lightness; flicker = sudden jumps.
* Optical flow ........ Farneback flow magnitude and flow-warp residual
                        ("change that motion cannot explain").

Thresholds are fixed a priori (documented in THRESHOLDS) and verified on
synthetic clips in tests/test_video_framework_selftest.py.  They are not fitted
to the historical PASS/FAIL labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

THRESHOLDS = {
    # hard cut
    "cut_hist_bhattacharyya": 0.20,
    "cut_mean_abs_diff": 25.0,
    "cut_relative_to_median": 6.0,
    # crossfade / ghost
    "ghost_offsets": (4, 8, 12),
    "ghost_mask_diff": 12.0,
    "ghost_min_mask_frac": 0.03,
    "ghost_min_base_diff": 15.0,
    "ghost_max_blend_ratio": 0.25,
    "ghost_pure_blend_ratio": 0.15,
    "ghost_same_structure_ncc": 0.90,
    "ghost_alpha_range": (0.15, 0.85),
    "ghost_max_contrast_ratio": 0.90,
    "ghost_min_run_frames": 3,
    "ghost_strong_area_frac": 0.15,
    # freeze
    "freeze_mean_abs_diff": 0.25,
    "freeze_min_run_frames": 12,
    # lighting
    "flicker_l_jump": 10.0,
    "lighting_global_drift": 25.0,
}

ANALYSIS_SIZE = (320, 180)


@dataclass
class Event:
    kind: str
    start_s: float
    end_s: float
    start_frame: int
    end_frame: int
    severity: str
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def to_analysis_gray(frame_bgr: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame_bgr, ANALYSIS_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(gray, (3, 3), 0)


def _hist(frame_bgr: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame_bgr, ANALYSIS_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def detect_cuts(frames_bgr: list[np.ndarray], fps: float) -> tuple[list[Event], list[float]]:
    th = THRESHOLDS
    hists = [_hist(f) for f in frames_bgr]
    grays = [to_analysis_gray(f) for f in frames_bgr]
    dists: list[float] = [0.0]
    events: list[Event] = []
    mads = [float(np.mean(np.abs(grays[i] - grays[i - 1]))) for i in range(1, len(grays))]
    typical = float(np.median(mads)) if mads else 0.0
    mad_limit = max(th["cut_mean_abs_diff"], th["cut_relative_to_median"] * typical)
    for i in range(1, len(frames_bgr)):
        d = float(cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA))
        mad = mads[i - 1]
        dists.append(d)
        if d >= th["cut_hist_bhattacharyya"] and mad >= mad_limit:
            events.append(
                Event("hard_cut", (i - 1) / fps, i / fps, i - 1, i, "major",
                      {"hist_distance": round(d, 4), "mean_abs_diff": round(mad, 2)})
            )
    return events, dists


def _gradient_energy(img: np.ndarray, mask: np.ndarray) -> float:
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return float(mag[mask].mean()) if mask.any() else 0.0


def blend_fit(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> dict | None:
    """Fit c ~ alpha*a + (1-alpha)*b on the region where a and b differ."""
    th = THRESHOLDS
    diff = np.abs(b - a)
    mask = diff > th["ghost_mask_diff"]
    frac = float(mask.mean())
    if frac < th["ghost_min_mask_frac"]:
        return None
    base = float(diff[mask].mean())
    am, bm, cm = a[mask], b[mask], c[mask]
    den = float(np.sum((am - bm) ** 2))
    if den <= 1e-6:
        return None
    alpha = float(np.clip(np.sum((cm - bm) * (am - bm)) / den, 0.0, 1.0))
    resid = float(np.mean(np.abs(cm - (alpha * am + (1 - alpha) * bm))))
    ga, gb, gc = (_gradient_energy(x, mask) for x in (a, b, c))
    contrast = gc / max(1e-6, 0.5 * (ga + gb))
    za, zb = am - am.mean(), bm - bm.mean()
    same_structure = float(np.sum(za * zb) / (np.linalg.norm(za) * np.linalg.norm(zb) + 1e-6))
    return {
        "same_structure_ncc": same_structure,
        "mask_frac": frac,
        "base_diff": base,
        "alpha": alpha,
        "blend_ratio": resid / max(base, 1e-6),
        "contrast_ratio": contrast,
    }


def detect_crossfades(grays: list[np.ndarray], fps: float) -> tuple[list[Event], list[dict]]:
    """Find runs of frames that are linear blends of their neighbours."""
    th = THRESHOLDS
    n = len(grays)
    per_frame: list[dict] = [{} for _ in range(n)]
    flags = np.zeros(n, dtype=bool)
    lo, hi = th["ghost_alpha_range"]
    for k in th["ghost_offsets"]:
        for t in range(k, n - k):
            fit = blend_fit(grays[t - k], grays[t + k], grays[t])
            if fit is None:
                continue
            is_ghost = (
                fit["base_diff"] >= th["ghost_min_base_diff"]
                and lo < fit["alpha"] < hi
                # a pure brightness/exposure ramp keeps the same structure: not a ghost
                and fit["same_structure_ncc"] < th["ghost_same_structure_ncc"]
                and (
                    fit["blend_ratio"] <= th["ghost_pure_blend_ratio"]
                    or (
                        fit["blend_ratio"] <= th["ghost_max_blend_ratio"]
                        and fit["contrast_ratio"] <= th["ghost_max_contrast_ratio"]
                    )
                )
            )
            prev = per_frame[t]
            if not prev or fit["blend_ratio"] < prev.get("blend_ratio", 9):
                per_frame[t] = {**{kk: round(v, 4) for kk, v in fit.items()}, "k": k, "ghost": bool(is_ghost)}
            if is_ghost:
                flags[t] = True
    events: list[Event] = []
    t = 0
    while t < n:
        if not flags[t]:
            t += 1
            continue
        s = t
        while t < n and flags[t]:
            t += 1
        e = t - 1
        if e - s + 1 >= th["ghost_min_run_frames"]:
            seg = [per_frame[i] for i in range(s, e + 1) if per_frame[i]]
            area = float(np.max([p["mask_frac"] for p in seg]))
            events.append(
                Event(
                    "crossfade_ghost",
                    s / fps,
                    e / fps,
                    s,
                    e,
                    "major" if area >= th["ghost_strong_area_frac"] else "minor",
                    {
                        "frames": e - s + 1,
                        "max_area_frac": round(area, 4),
                        "min_blend_ratio": round(float(np.min([p["blend_ratio"] for p in seg])), 4),
                        "mean_contrast_ratio": round(float(np.mean([p["contrast_ratio"] for p in seg])), 4),
                    },
                )
            )
    return events, per_frame


def detect_freezes(grays: list[np.ndarray], fps: float) -> list[Event]:
    th = THRESHOLDS
    still = [False] + [
        float(np.mean(np.abs(grays[i] - grays[i - 1]))) < th["freeze_mean_abs_diff"]
        for i in range(1, len(grays))
    ]
    events: list[Event] = []
    i = 0
    while i < len(still):
        if not still[i]:
            i += 1
            continue
        s = i
        while i < len(still) and still[i]:
            i += 1
        if i - s >= th["freeze_min_run_frames"]:
            events.append(Event("freeze", (s - 1) / fps, (i - 1) / fps, s - 1, i - 1, "minor", {"frames": i - s + 1}))
    return events


def lighting_profile(frames_bgr: list[np.ndarray], fps: float, cut_frames: set[int]) -> dict:
    th = THRESHOLDS
    ls = []
    for f in frames_bgr:
        small = cv2.resize(f, ANALYSIS_SIZE, interpolation=cv2.INTER_AREA)
        ls.append(float(cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[..., 0].mean()) * 100.0 / 255.0)
    ls_arr = np.array(ls)
    jumps = np.abs(np.diff(ls_arr)) if len(ls_arr) > 1 else np.array([0.0])
    flicker = [
        Event("lighting_flicker", i / fps, (i + 1) / fps, i, i + 1, "minor", {"delta_L": round(float(jumps[i]), 2)})
        for i in range(len(jumps))
        if jumps[i] >= th["flicker_l_jump"] and (i + 1) not in cut_frames
    ]
    return {
        "mean_L_first": round(float(ls_arr[0]), 2),
        "mean_L_last": round(float(ls_arr[-1]), 2),
        "max_abs_drift_L": round(float(np.max(np.abs(ls_arr - ls_arr[0]))), 2),
        "max_consecutive_jump_L": round(float(jumps.max()), 2),
        "flicker_events": [e.as_dict() for e in flicker],
        "series_L": [round(x, 2) for x in ls_arr[:: max(1, int(fps // 4))].tolist()],
    }


def optical_flow_profile(grays: list[np.ndarray], fps: float) -> dict:
    mags, unexplained = [], []
    h, w = grays[0].shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    for i in range(1, len(grays)):
        prev = grays[i - 1].astype(np.uint8)
        cur = grays[i].astype(np.uint8)
        flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.linalg.norm(flow, axis=2)
        mags.append(float(np.median(mag)))
        # warp current back onto previous using the flow; residual = change motion cannot explain
        warped = cv2.remap(grays[i], gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR)
        unexplained.append(float(np.mean(np.abs(warped - grays[i - 1]))))
    mags_a, un_a = np.array(mags), np.array(unexplained)
    step = max(1, int(fps // 4))
    return {
        "median_flow_px": round(float(np.median(mags_a)), 3),
        "p95_flow_px": round(float(np.percentile(mags_a, 95)), 3),
        "median_unexplained_change": round(float(np.median(un_a)), 3),
        "max_unexplained_change": round(float(un_a.max()), 3),
        "max_unexplained_t_s": round(float((int(un_a.argmax()) + 1) / fps), 3),
        "series_flow": [round(x, 3) for x in mags_a[::step].tolist()],
        "series_unexplained": [round(x, 3) for x in un_a[::step].tolist()],
    }


def ncc(a_bgr: np.ndarray, b_bgr: np.ndarray, size=(160, 90)) -> float:
    """Zero-mean normalised cross-correlation of two images (grayscale, small, blurred)."""
    def prep(x):
        g = cv2.cvtColor(cv2.resize(x, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = cv2.GaussianBlur(g, (5, 5), 0)
        g -= g.mean()
        return g / (np.linalg.norm(g) + 1e-6)
    return float(np.sum(prep(a_bgr) * prep(b_bgr)))


def analyse_temporal(frames_bgr: list[np.ndarray], fps: float) -> dict:
    grays = [to_analysis_gray(f) for f in frames_bgr]
    cuts, hist_d = detect_cuts(frames_bgr, fps)
    ghosts, ghost_frames = detect_crossfades(grays, fps)
    freezes = detect_freezes(grays, fps)
    light = lighting_profile(frames_bgr, fps, {e.end_frame for e in cuts})
    flow = optical_flow_profile(grays, fps)
    scored = [p for p in ghost_frames if p]
    return {
        "thresholds": {k: list(v) if isinstance(v, tuple) else v for k, v in THRESHOLDS.items()},
        "hard_cuts": [e.as_dict() for e in cuts],
        "crossfade_events": [e.as_dict() for e in ghosts],
        "freeze_events": [e.as_dict() for e in freezes],
        "max_hist_distance": round(float(max(hist_d)), 4),
        "min_blend_ratio": round(float(min((p["blend_ratio"] for p in scored), default=1.0)), 4),
        "ghost_frame_count": int(sum(1 for p in scored if p.get("ghost"))),
        "lighting": light,
        "optical_flow": flow,
    }


DENSE_THRESHOLDS = {"offsets": (1, 2), "min_run_frames": 2}


def dense_window_analysis(grays: list[np.ndarray], fps: float, start: int, end: int) -> dict:
    """Every-frame inspection of a suspicious window (catches 2-3 frame ghosting).

    Same blend rule as detect_crossfades but with neighbour offsets of 1-2 frames,
    plus consecutive-frame SSIM for every frame in the window.
    """
    from skimage.metrics import structural_similarity

    th = THRESHOLDS
    lo, hi = th["ghost_alpha_range"]
    rows, flags = [], []
    for t in range(max(1, start), min(len(grays) - 1, end + 1)):
        row = {"frame": t, "t_s": round(t / fps, 3),
               "ssim_prev": round(float(structural_similarity(grays[t - 1].astype(np.uint8), grays[t].astype(np.uint8), data_range=255)), 4)}
        ghost = False
        for k in DENSE_THRESHOLDS["offsets"]:
            if t - k < 0 or t + k >= len(grays):
                continue
            fit = blend_fit(grays[t - k], grays[t + k], grays[t])
            if fit is None:
                continue
            g = (fit["base_diff"] >= th["ghost_min_base_diff"] and lo < fit["alpha"] < hi
                 and fit["same_structure_ncc"] < th["ghost_same_structure_ncc"]
                 and (fit["blend_ratio"] <= th["ghost_pure_blend_ratio"]
                      or (fit["blend_ratio"] <= th["ghost_max_blend_ratio"] and fit["contrast_ratio"] <= th["ghost_max_contrast_ratio"])))
            row[f"k{k}"] = {kk: round(v, 4) for kk, v in fit.items()}
            ghost = ghost or g
        row["ghost"] = ghost
        row["area"] = max((row[f"k{k}"]["mask_frac"] for k in DENSE_THRESHOLDS["offsets"] if f"k{k}" in row), default=0.0)
        rows.append(row)
        flags.append(ghost)
    events, i = [], 0
    while i < len(flags):
        if flags[i]:
            s = i
            while i < len(flags) and flags[i]:
                i += 1
            if i - s >= DENSE_THRESHOLDS["min_run_frames"]:
                area = max(r["area"] for r in rows[s:i])
                events.append(Event("fine_ghost", rows[s]["t_s"], rows[i - 1]["t_s"], rows[s]["frame"], rows[i - 1]["frame"],
                                    "major" if area >= th["ghost_strong_area_frac"] else "minor",
                                    {"frames": i - s, "max_area_frac": round(area, 4)}).as_dict())
        else:
            i += 1
    return {"start_frame": start, "end_frame": end, "frames": rows, "fine_ghost_events": events,
            "min_ssim": round(min((r["ssim_prev"] for r in rows), default=1.0), 4)}
