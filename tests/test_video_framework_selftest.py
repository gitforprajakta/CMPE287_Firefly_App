"""Self-tests for the Member 3 video oracle.

These run on synthetic clips and deliberately invalid inputs, so they check that
the detectors fire on known defects and stay silent on known-good motion.  They
need no Firefly output, no network and no pretrained models (except the
metadata tests, which need ffmpeg/ffprobe).

Run:  pytest tests/test_video_framework_selftest.py -v
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from video_checks import decision
from video_checks import temporal_continuity as tc
from video_checks import video_oracle as vo

FPS = 24.0
ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- synthetic scenes

def _texture(seed: int, w: int = 640, h: int = 360) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h // 8, w // 8, 3), dtype=np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(25):
        x, y = rng.integers(0, w), rng.integers(0, h)
        cv2.rectangle(img, (int(x), int(y)), (int(x) + 60, int(y) + 40), tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return img


def _wide(seed: int) -> np.ndarray:
    return _texture(seed, 1600, 360)


def pan_clip(n: int = 48, px_per_frame: int = 6, seed: int = 1) -> list[np.ndarray]:
    wide = _wide(seed)
    return [wide[:, i * px_per_frame:i * px_per_frame + 640].copy() for i in range(n)]


def crossfade_clip(fade_frames: int, n_each: int = 24) -> list[np.ndarray]:
    a, b = _texture(10), _texture(20)
    out = [a.copy() for _ in range(n_each)]
    for i in range(1, fade_frames + 1):
        al = i / (fade_frames + 1)
        out.append(cv2.addWeighted(a, 1 - al, b, al, 0))
    out += [b.copy() for _ in range(n_each)]
    return out


def cut_clip() -> list[np.ndarray]:
    a, b = _texture(30), _texture(40)
    return [a.copy() for _ in range(24)] + [b.copy() for _ in range(24)]


def moving_object_clip(n: int = 48) -> list[np.ndarray]:
    bg = _texture(50)
    out = []
    for i in range(n):
        f = bg.copy()
        cv2.circle(f, (40 + i * 10, 180), 40, (40, 200, 240), -1)
        out.append(f)
    return out


def brightness_ramp_clip(n: int = 48) -> list[np.ndarray]:
    a = _texture(60).astype(np.float32)
    return [np.clip(a * (0.6 + 0.4 * i / n), 0, 255).astype(np.uint8) for i in range(n)]


def freeze_clip() -> list[np.ndarray]:
    return pan_clip(12) + [pan_clip(12)[-1].copy() for _ in range(24)] + pan_clip(12, seed=1)


def _grays(frames):
    return [tc.to_analysis_gray(f) for f in frames]


# ----------------------------------------------------------------------------- temporal detectors

@pytest.mark.parametrize("fade_frames", [8, 24])
def test_crossfade_detected(fade_frames):
    events, _ = tc.detect_crossfades(_grays(crossfade_clip(fade_frames)), FPS)
    assert events, f"{fade_frames}-frame crossfade not detected"
    assert any(e.severity == "major" for e in events)


def test_hard_cut_detected():
    cuts, _ = tc.detect_cuts(cut_clip(), FPS)
    assert len(cuts) == 1 and cuts[0].end_frame == 24


@pytest.mark.parametrize("name,clip", [
    ("fast pan", lambda: pan_clip(px_per_frame=14)),
    ("slow pan", lambda: pan_clip(px_per_frame=3)),
    ("moving object", moving_object_clip),
    ("brightness ramp", brightness_ramp_clip),
])
def test_clean_motion_not_flagged(name, clip):
    frames = clip()
    events, _ = tc.detect_crossfades(_grays(frames), FPS)
    cuts, _ = tc.detect_cuts(frames, FPS)
    assert not events, f"{name}: false crossfade {[e.as_dict() for e in events]}"
    assert not cuts, f"{name}: false cut"


def test_freeze_detected():
    ev = tc.detect_freezes(_grays(freeze_clip()), FPS)
    assert ev and (ev[0].end_frame - ev[0].start_frame + 1) >= 12


def test_dense_window_finds_short_ghost():
    frames = crossfade_clip(4)
    d = tc.dense_window_analysis(_grays(frames), FPS, 18, 34)
    assert d["fine_ghost_events"], "dense (k=1,2) analysis missed a 4-frame blend"


def test_dense_window_clean_on_pan():
    d = tc.dense_window_analysis(_grays(pan_clip()), FPS, 10, 30)
    assert not d["fine_ghost_events"]


# ----------------------------------------------------------------------------- media / metadata

def _write_mp4(path: Path, frames, fps=24, size=(1920, 1080)):
    ff = shutil.which("ffmpeg")
    if ff is None:
        pytest.skip("ffmpeg not installed")
    raw = path.with_suffix(".avi")
    w = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for f in frames:
        w.write(cv2.resize(f, size))
    w.release()
    subprocess.run([ff, "-y", "-v", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(path)],
                   check=True)
    raw.unlink()


EXPECTED = {"width": 1920, "height": 1080, "fps": 24, "duration_s": 2}


def test_metadata_pass_on_conforming_clip(tmp_path):
    p = tmp_path / "ok.mp4"
    _write_mp4(p, pan_clip(48))
    probe, dec = vo.ffprobe(p), vo.ffmpeg_decode_errors(p)
    full, _, _ = vo.decode_video(p)
    m = vo.check_metadata(probe, dec, len(full), EXPECTED)
    assert m["status"] == "PASS", m


def test_metadata_fail_on_wrong_resolution_and_duration(tmp_path):
    p = tmp_path / "bad.mp4"
    _write_mp4(p, pan_clip(36), size=(1280, 720))
    probe, dec = vo.ffprobe(p), vo.ffmpeg_decode_errors(p)
    full, _, _ = vo.decode_video(p)
    m = vo.check_metadata(probe, dec, len(full), EXPECTED)
    assert m["status"] == "FAIL"
    assert not m["checks"]["resolution_1080p"]["pass"] and not m["checks"]["duration"]["pass"]


def test_corrupt_file_fails_metadata(tmp_path):
    p = tmp_path / "corrupt.mp4"
    p.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"garbage" * 500)
    probe, dec = vo.ffprobe(p), vo.ffmpeg_decode_errors(p)
    m = vo.check_metadata(probe, dec, 0, EXPECTED)
    assert m["status"] == "FAIL"


def test_missing_file_is_blocked_not_pass():
    case = {"requirements": ["M3-R1", "M3-R4", "M3-R8"]}
    res = vo.analyse_video(None, case, ROOT / "does_not_exist.mp4", ROOT, EXPECTED)
    reqs = decision.decide(case, res, {}, [])
    assert res["exists"] is False
    assert all(r["verdict"] == decision.BLOCKED for r in reqs.values())


# ----------------------------------------------------------------------------- decision fusion

def _r(verdict):
    return {"verdict": verdict}


def test_scenario_precedence():
    sv = decision.scenario_verdict
    assert sv("PASS", {"a": _r("PASS"), "b": _r("PASS (minor)")}) == "PASS (minor)"
    assert sv("PASS", {"a": _r("PASS"), "b": _r("INCONCLUSIVE")}) == "INCONCLUSIVE"
    assert sv("PASS", {"a": _r("BLOCKED"), "b": _r("INCONCLUSIVE")}) == "BLOCKED"
    assert sv("PASS", {"a": _r("FAIL"), "b": _r("BLOCKED")}) == "FAIL"
    assert sv("FAIL", {"a": _r("PASS")}) == "FAIL", "a metadata failure must fail the scenario"


def test_r9_never_passes_on_incomplete_evidence():
    r9 = decision.r9_duration
    assert r9({"M3-R3": _r("PASS"), "M3-R4": _r("PASS"), "M3-R8": _r("PASS (minor)")})["verdict"] == "PASS"
    assert r9({"M3-R3": _r("INCONCLUSIVE"), "M3-R4": _r("PASS"), "M3-R8": _r("PASS")})["verdict"] == "INCONCLUSIVE"
    assert r9({"M3-R3": _r("PASS"), "M3-R4": _r("FAIL"), "M3-R8": _r("PASS")})["verdict"] == "FAIL"
    assert r9({})["verdict"] == "INCONCLUSIVE"


def test_evaluation_error_becomes_blocked_not_pass():
    case = {"requirements": ["M3-R4"]}
    res = {"exists": True, "temporal": {}}  # deliberately malformed measurements
    out = decision.decide(case, res, {}, [])
    assert out["M3-R4"]["verdict"] == decision.BLOCKED


def test_semantic_failure_blocks_r2_r7():
    case = {"requirements": ["M3-R2", "M3-R7"]}
    out = decision.decide(case, {"exists": True, "temporal": {}}, {"error": "model load failed"}, [])
    assert {x["verdict"] for x in out.values()} == {decision.BLOCKED}


# ----------------------------------------------------------------------------- independence

def test_no_historical_labels_in_evaluator_inputs():
    manifest = json.loads((ROOT / "prompts" / "video_continuity" / "manifest.json").read_text())
    text = json.dumps(manifest["cases"]).upper()
    for banned in ('"PASS"', '"FAIL"', "BUG-", "HISTORICAL", "EXPECTED_VERDICT"):
        assert banned not in text, f"manifest cases contain {banned}"
    for mod in ("video_checks/decision.py", "video_checks/video_oracle.py", "video_checks/pipeline.py",
                "video_checks/semantic_validator.py", "video_checks/temporal_continuity.py"):
        src = (ROOT / mod).read_text()
        assert "member3_historical_results" not in src, f"{mod} reads historical results"


def test_no_external_ai_api_clients():
    for mod in Path(ROOT / "video_checks").glob("*.py"):
        src = mod.read_text().lower()
        for banned in ("import anthropic", "import openai", "google.generativeai", "from google import genai"):
            assert banned not in src, f"{mod.name} uses an external AI API ({banned})"

