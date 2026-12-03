"""Local, pretrained-model semantic measurements for Member 3 (no external AI APIs).

Models (Hugging Face Transformers, executed locally on CPU/MPS):

* CLIP  ``openai/clip-vit-base-patch16``  - zero-shot attribute and scene scoring.
  - student-crop attributes: lavender T-shirt, black backpack, dark jeans, long dark
    hair, white sneakers, notebook in hand.  Each attribute is a *contrastive* prompt
    set; a frame "shows" the attribute when the positive prompt is the arg-max.
  - whole-frame scene label (outdoor campus / entrance / hallway / classroom) and
    scene-embedding continuity between consecutive sampled frames.
* X-CLIP ``microsoft/xclip-base-patch32`` (Kinetics-400 video-text model) - zero-shot
  action recognition on sliding 8-frame clips to recover the order of the actions
  requested by the prompt (phrases stored in the manifest).

Every measurement reports its own margin.  When the reference frame itself does not
show an attribute, or the margins are too small, the caller returns INCONCLUSIVE.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HF_CACHE = Path(os.environ.get("M3_HF_CACHE", ROOT / ".hf_cache" / "hub"))
CLIP_ID = "openai/clip-vit-base-patch16"
XCLIP_ID = "microsoft/xclip-base-patch32"

ATTRIBUTES = {
    "lavender_tshirt": ["a person wearing a lavender t-shirt", "a person wearing a white t-shirt",
                        "a person wearing a black t-shirt", "a person wearing a red t-shirt",
                        "a person wearing a blue t-shirt", "a person wearing a green t-shirt",
                        "a person wearing a jacket"],
    "black_backpack": ["a person wearing a black backpack", "a person without a backpack"],
    "dark_jeans": ["a person wearing dark blue jeans", "a person wearing shorts", "a person wearing a skirt",
                   "a person wearing light-colored trousers"],
    "long_dark_hair": ["a woman with long dark hair", "a woman with short hair", "a woman with blonde hair"],
    "white_sneakers": ["a person wearing white sneakers", "a person wearing black shoes", "a person wearing sandals"],
    "notebook_in_hand": ["a person holding a notebook", "a person with empty hands"],
}
R2_ATTRIBUTES = ["lavender_tshirt", "dark_jeans", "long_dark_hair", "white_sneakers", "black_backpack"]
# Viewpoint gating: an attribute is only scored in frames where it can be seen.
# MediaPipe facing: "toward_camera" or "away_or_side". None = any view.
ATTRIBUTE_VIEW = {"lavender_tshirt": "toward_camera", "black_backpack": "away_or_side", "notebook_in_hand": "toward_camera"}
# Body-part visibility gating from MediaPipe landmarks (legs hidden behind desks, feet out of frame).
ATTRIBUTE_PARTS = {"dark_jeans": "legs_visible", "white_sneakers": "feet_visible"}

SCENES = {
    "outdoor_campus": "a photo of an outdoor university campus walkway",
    "building_entrance": "a photo of the stone steps and entrance of a university building",
    "hallway": "a photo of an indoor school hallway corridor",
    "classroom": "a photo of the inside of a classroom with desks",
}

SEMANTIC_THRESHOLDS = {
    "attribute_sample_every_n_frames": 2,
    "attribute_stable_frac": 0.80,
    "attribute_change_min_s": 1.0,
    "attribute_min_crop_px": 150,
    "attribute_absent_margin": 0.25,
    "attribute_anchor_window_s": 0.5,
    "attribute_anchor_min_recognition": 0.80,
    "scene_sample_every_n_frames": 2,
    "scene_label_min_s": 1.0,
    "scene_embedding_jump": 0.80,
    "xclip_window_s": 1.0,
    "xclip_step_s": 0.5,
    "xclip_frames": 8,
    "xclip_min_peak_margin": 0.15,
}


def _device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


class SemanticModels:
    def __init__(self) -> None:
        import torch
        import transformers
        from transformers import CLIPModel, CLIPProcessor, XCLIPModel, XCLIPProcessor

        self.torch = torch
        self.device = _device()
        kw = {"cache_dir": str(HF_CACHE)}
        self.clip = CLIPModel.from_pretrained(CLIP_ID, **kw).to(self.device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(CLIP_ID, **kw)
        self.xclip = XCLIPModel.from_pretrained(XCLIP_ID, **kw).to(self.device).eval()
        self.xclip_proc = XCLIPProcessor.from_pretrained(XCLIP_ID, **kw)
        self.versions = {"transformers": transformers.__version__, "torch": torch.__version__,
                         "clip": CLIP_ID, "xclip": XCLIP_ID, "device": self.device}
        self._text_cache: dict[tuple[str, ...], object] = {}

    # ------------------------------------------------------------------ CLIP
    def _text_emb(self, prompts: list[str]):
        key = tuple(prompts)
        if key not in self._text_cache:
            with self.torch.no_grad():
                t = self.clip_proc(text=prompts, return_tensors="pt", padding=True).to(self.device)
                e = self.clip.get_text_features(**t)
                self._text_cache[key] = e / e.norm(dim=-1, keepdim=True)
        return self._text_cache[key]

    def image_embs(self, images_bgr: list[np.ndarray], batch: int = 32):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(images_bgr), batch):
                rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images_bgr[i:i + batch]]
                px = self.clip_proc(images=rgb, return_tensors="pt").to(self.device)
                e = self.clip.get_image_features(**px)
                out.append(e / e.norm(dim=-1, keepdim=True))
        return self.torch.cat(out) if out else None

    def zero_shot(self, img_embs, prompts: list[str]) -> np.ndarray:
        t = self._text_emb(prompts)
        logits = 100.0 * img_embs @ t.T
        return logits.softmax(dim=-1).float().cpu().numpy()

    # ------------------------------------------------------------------ X-CLIP
    def xclip_scores(self, clips_rgb: list[list[np.ndarray]], phrases: list[str]) -> np.ndarray:
        probs = []
        with self.torch.no_grad():
            txt = self.xclip_proc.tokenizer(phrases, return_tensors="pt", padding=True).to(self.device)
            for clip in clips_rgb:
                px = self.xclip_proc.image_processor([clip], return_tensors="pt")["pixel_values"].to(self.device)
                out = self.xclip(input_ids=txt["input_ids"], attention_mask=txt["attention_mask"], pixel_values=px)
                probs.append(out.logits_per_video.softmax(dim=-1)[0].float().cpu().numpy())
        return np.array(probs)


def student_crop(frame_small: np.ndarray, box) -> np.ndarray | None:
    x1, y1, x2, y2 = (int(v) for v in box)
    h, w = frame_small.shape[:2]
    pad_x, pad_y = int(0.1 * (x2 - x1)), int(0.05 * (y2 - y1))
    crop = frame_small[max(0, y1 - pad_y): min(h, y2 + pad_y), max(0, x1 - pad_x): min(w, x2 + pad_x)]
    if crop.size == 0 or crop.shape[0] < 32 or crop.shape[1] < 16:
        return None
    side = max(crop.shape[:2])
    canvas = np.full((side, side, 3), 127, dtype=np.uint8)
    oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return canvas


def _runs(flags) -> list[tuple[int, int]]:
    out, i = [], 0
    while i < len(flags):
        if flags[i]:
            s = i
            while i < len(flags) and flags[i]:
                i += 1
            out.append((s, i - 1))
        else:
            i += 1
    return out


def attribute_timelines(models: SemanticModels, frames_small, frames_info, ref_crops: list[np.ndarray], fps: float,
                        last_anchor: bool = True) -> dict:
    th = SEMANTIC_THRESHOLDS
    step = th["attribute_sample_every_n_frames"]
    idx, crops, facing = [], [], []
    for f in frames_info:
        if f["i"] % step == 0 and "student_box" in f:
            x1, y1, x2, y2 = f["student_box"]
            if y2 - y1 < th["attribute_min_crop_px"]:
                continue  # CLIP input is 224 px; smaller crops are unreliable
            c = student_crop(frames_small[f["i"]], f["student_box"])
            if c is not None:
                idx.append(f["i"])
                crops.append(c)
                facing.append(f)
    result = {"sampled_frames": len(idx), "attributes": {}}
    if not crops:
        return result
    embs = models.image_embs(crops)
    ref_embs = models.image_embs(ref_crops) if ref_crops else None
    min_run = max(1, int(th["attribute_change_min_s"] * fps / step))
    for name, prompts in ATTRIBUTES.items():
        p_all = models.zero_shot(embs, prompts)
        view, part = ATTRIBUTE_VIEW.get(name), ATTRIBUTE_PARTS.get(name)
        keep = np.array([(view is None or fc.get("facing") == view) and (part is None or bool(fc.get(part)))
                         for fc in facing], dtype=bool)
        a_idx = [i for i, k in zip(idx, keep) if k]
        p = p_all[keep]
        if len(p) == 0:
            result["attributes"][name] = {"reference_shows": None, "view": view, "body_part_gate": part, "eligible_samples": 0,
                                          "anchor_samples": 0, "anchor_recognition": None, "reliable": False,
                                          "frac_frames_showing": None, "mean_positive_prob": None,
                                          "absent_runs": [], "per_frame": {}}
            continue
        shows = p.argmax(axis=1) == 0
        confident_absent = (p[:, 1:].max(axis=1) - p[:, 0]) >= th["attribute_absent_margin"]
        ref_shows = None
        if ref_embs is not None:
            rp = models.zero_shot(ref_embs, prompts)
            ref_shows = bool((rp.argmax(axis=1) == 0).any())
        absent_runs = [(s, e) for s, e in _runs(confident_absent) if e - s + 1 >= min_run]
        # self-calibration: in the first/last 0.5 s the video matches the reference image, so a reliable
        # detector must recognise the attribute there
        n_frames = len(frames_small)
        aw = th["attribute_anchor_window_s"] * fps
        anchor = [bool(v) for i, v in zip(a_idx, shows) if i <= aw or (last_anchor and i >= n_frames - 1 - aw)]
        anchor_rate = (sum(anchor) / len(anchor)) if anchor else None
        reliable = anchor_rate is not None and anchor_rate >= th["attribute_anchor_min_recognition"]
        result["attributes"][name] = {
            "reference_shows": ref_shows,
            "view": view, "body_part_gate": part,
            "eligible_samples": int(len(p)),
            "frac_frames_showing": round(float(shows.mean()), 4),
            "mean_positive_prob": round(float(p[:, 0].mean()), 4),
            "anchor_samples": len(anchor), "anchor_recognition": round(anchor_rate, 4) if anchor_rate is not None else None,
            "reliable": reliable,
            "absent_runs": [{"start_s": round(a_idx[s] / fps, 3), "end_s": round(a_idx[e] / fps, 3), "samples": e - s + 1}
                            for s, e in absent_runs],
            "per_frame": {int(i): bool(v) for i, v in zip(a_idx, shows)},
        }
    return result


def scene_timeline(models: SemanticModels, frames_small, fps: float) -> dict:
    th = SEMANTIC_THRESHOLDS
    step = th["scene_sample_every_n_frames"]
    idx = list(range(0, len(frames_small), step))
    embs = models.image_embs([frames_small[i] for i in idx])
    keys = list(SCENES)
    p = models.zero_shot(embs, [SCENES[k] for k in keys])
    labels = [keys[j] for j in p.argmax(axis=1)]
    sims = (embs[1:] * embs[:-1]).sum(dim=-1).float().cpu().numpy() if len(idx) > 1 else np.array([1.0])
    min_run = max(1, int(th["scene_label_min_s"] * fps / step))
    segments = []
    for lab in keys:
        for s, e in _runs(np.array([l == lab for l in labels])):
            if e - s + 1 >= min_run:
                segments.append({"label": lab, "start_s": round(idx[s] / fps, 3), "end_s": round(idx[e] / fps, 3)})
    segments.sort(key=lambda d: d["start_s"])
    jumps = [{"t_s": round(idx[i + 1] / fps, 3), "cosine": round(float(v), 4)} for i, v in enumerate(sims)
             if v < th["scene_embedding_jump"]]
    return {"segments": segments, "embedding_min_cosine": round(float(sims.min()), 4),
            "embedding_jumps": jumps, "label_counts": {k: labels.count(k) for k in keys}}


def action_order(models: SemanticModels, frames_small, fps: float, phrases: list[str],
                 contrast: list[str] | None = None) -> dict:
    """Slide an X-CLIP window over the whole video and locate each expected action."""
    th = SEMANTIC_THRESHOLDS
    n = len(frames_small)
    win, stepf = int(th["xclip_window_s"] * fps), max(1, int(th["xclip_step_s"] * fps))
    starts = list(range(0, max(1, n - win + 1), stepf))
    clips, centers = [], []
    for s in starts:
        sel = np.linspace(s, min(n - 1, s + win - 1), th["xclip_frames"]).round().astype(int)
        clips.append([cv2.cvtColor(cv2.resize(frames_small[i], (224, 224)), cv2.COLOR_BGR2RGB) for i in sel])
        centers.append((s + win / 2) / fps)
    contrast = contrast or []
    probs_all = models.xclip_scores(clips, phrases + contrast)
    probs = probs_all[:, : len(phrases)]
    k = len(phrases)
    chance = 1.0 / (k + len(contrast))
    top = probs_all.argmax(axis=1)
    per_phrase = []
    for j, ph in enumerate(phrases):
        wins = [c for c, t in zip(centers, top) if t == j]
        peak = float(probs[:, j].max())
        # probability-weighted time centroid (relative to chance level)
        w = np.clip(probs[:, j] - chance, 0, None)
        centroid = float(np.sum(w * np.array(centers)) / w.sum()) if w.sum() > 0 else None
        per_phrase.append({"phrase": ph, "peak_prob": round(peak, 4), "peak_t_s": round(centers[int(probs[:, j].argmax())], 3),
                           "centroid_t_s": round(centroid, 3) if centroid is not None else None,
                           "top_windows": len(wins), "detected": peak >= chance + th["xclip_min_peak_margin"] and len(wins) > 0})
    detected = all(p["detected"] for p in per_phrase)
    cents = [p["centroid_t_s"] for p in per_phrase]
    ordered = all(a is not None and b is not None and a < b for a, b in zip(cents, cents[1:])) if k > 1 else True
    reversed_pairs = [(per_phrase[i]["phrase"], per_phrase[i + 1]["phrase"]) for i in range(k - 1)
                      if cents[i] is not None and cents[i + 1] is not None and cents[i] > cents[i + 1]]
    contrast_top = {c: int(sum(1 for t in top if t == k + j)) for j, c in enumerate(contrast)}
    return {"phrases": per_phrase, "all_detected": detected, "ordered": ordered, "reversed_pairs": reversed_pairs,
            "contrast_phrases": contrast, "contrast_top_windows": contrast_top,
            "window_centers_s": [round(c, 3) for c in centers],
            "window_probs": [[round(float(x), 4) for x in row] for row in probs_all]}
