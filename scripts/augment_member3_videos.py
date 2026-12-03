"""Member 3 – test data augmentation for the video continuity suite (done in code, no Firefly credits).

Creates changed copies of the existing Firefly MP4s and runs the same video oracle on them, then checks that
each verdict changed (or did not change) the way it should. Two kinds of augmentation:

1. Harmless changes (metamorphic tests) – the video content is the same, only the picture quality changes:
   darker, brighter, lower contrast, slight blur, camera noise, heavy re-compression.
   Expected: no requirement flips between FAIL and not-FAIL (a real defect stays FAIL, no new FAIL appears).

2. Injected defects (mutation tests) – a known continuity defect is inserted into a clean video:
   abrupt double image, gradual crossfade, hard cut to another scene, 1-second freeze, brightness flicker.
   Expected: the requirement that covers that defect becomes FAIL (R4, R4, R4, R5, R6 respectively).
   R8 (severe ghosting) only fails for ghosts covering >= 15% of the frame; its verdict is reported alongside.

  python scripts/augment_member3_videos.py                 # default: V06 (harmless changes + injected defects)
  python scripts/augment_member3_videos.py --sources M3-V03 --defect-source M3-V06 --only-variants dark,ghost

Outputs: evidence/videos/member3/augmented/*.mp4 (regenerated on every run; not committed),
         evidence/video_runs/Augmentation/<variant>/ (frame evidence per variant),
         evidence/member3_augmentation_report.json and .csv
Existing videos, manifest, rules and reports are never modified.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

AUG_DIR = ROOT / "evidence" / "videos" / "member3" / "augmented"
RUN_DIR = ROOT / "evidence" / "video_runs" / "Augmentation"
REPORT = ROOT / "evidence" / "member3_augmentation_report"
FPS = 24

# ---------------------------------------------------------------------------- harmless changes (ffmpeg filters)
BENIGN = {
    "dark":       ("eq=brightness=-0.12", "15% darker picture"),
    "bright":     ("eq=brightness=0.10", "10% brighter picture"),
    "low_contrast": ("eq=contrast=0.75", "contrast reduced to 75%"),
    "blur":       ("gblur=sigma=1.5", "slight Gaussian blur"),
    "noise":      ("noise=alls=10:allf=t", "temporal camera noise"),
    "compressed": (None, "re-encoded at low quality (CRF 35)"),
}

# ---------------------------------------------------------------------------- injected defects (frame edits)
# name -> (description, requirements that must become FAIL)
DEFECTS = {
    "ghost":   ("abrupt double image: 50% blend with the frame 1 s earlier for 8 frames at 3.0 s", ["M3-R4"]),
    "crossfade": ("gradual crossfade at 3.0 s: blend with the frame 1 s later, fading in to 50% and out over 16 frames", ["M3-R4"]),
    "cut":     ("hard cut at 4.0 s to the V01 outdoor scene for the rest of the clip", ["M3-R4"]),
    "freeze":  ("same frame held for 1.0 s at 3.0 s (next frames dropped, length unchanged)", ["M3-R5"]),
    "flicker": ("brightness jumps +/-25% on alternating frames for 0.5 s at 3.0 s", ["M3-R6"]),
}


def ffmpeg_filter(src: Path, dst: Path, vf: str | None, crf: int = 18) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src)]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-r", str(FPS), "-an", str(dst)]
    subprocess.run(cmd, check=True)


def read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def write_frames(frames: list[np.ndarray], dst: Path) -> None:
    h, w = frames[0].shape[:2]
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                             "-pix_fmt", "yuv420p", "-an", str(dst)], stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {dst}")


def inject(name: str, frames: list[np.ndarray], other: list[np.ndarray]) -> list[np.ndarray]:
    out = [f.copy() for f in frames]
    t = 3 * FPS
    if name == "ghost":
        for i in range(t, t + 8):
            out[i] = cv2.addWeighted(frames[i], 0.5, frames[i - FPS], 0.5, 0)
    elif name == "crossfade":
        for k in range(16):
            a = 0.5 * (1 - abs(k - 7.5) / 8)  # 0 -> 0.5 -> 0
            out[t + k] = cv2.addWeighted(frames[t + k], 1 - a, frames[t + k + FPS], a, 0)
    elif name == "cut":
        start = 4 * FPS
        for i in range(start, len(out)):
            out[i] = cv2.resize(other[min(i - start, len(other) - 1)], (out[i].shape[1], out[i].shape[0]))
    elif name == "freeze":
        for i in range(t, t + FPS):
            out[i] = frames[t].copy()
    elif name == "flicker":
        for k, i in enumerate(range(t, t + FPS // 2)):
            out[i] = cv2.convertScaleAbs(frames[i], alpha=1.25 if k % 2 == 0 else 0.75, beta=0)
    return out


def is_fail(verdict: str) -> bool:
    return verdict == "FAIL"


def main() -> int:
    ap = argparse.ArgumentParser(description="Augment Member 3 videos in code and re-run the video oracle on them.")
    ap.add_argument("--sources", default="M3-V06", help="cases that get the harmless changes")
    ap.add_argument("--defect-source", default="M3-V06", help="clean case that gets the injected defects")
    ap.add_argument("--cut-from", default="M3-V01", help="case whose frames are spliced in for the hard cut")
    ap.add_argument("--only-variants", default="", help="comma list, e.g. dark,ghost (default: all)")
    args = ap.parse_args()

    from video_checks import pipeline, video_oracle as vo
    manifest = pipeline.load_manifest()
    cases = {c["case_id"]: c for c in manifest["cases"]}
    src_dir = ROOT / manifest["video_dir"]
    only = {v for v in args.only_variants.split(",") if v}
    AUG_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    # ---- build the augmented videos
    jobs = []  # (variant_id, source_case, kind, name, description, expected_fail_reqs, path)
    for cid in [c for c in args.sources.split(",") if c]:
        for name, (vf, desc) in BENIGN.items():
            if only and name not in only:
                continue
            dst = AUG_DIR / f"{Path(cases[cid]['video_file']).stem}__{name}.mp4"
            print(f"[augment] {cid} {name}: {desc}", flush=True)
            ffmpeg_filter(src_dir / cases[cid]["video_file"], dst, vf, crf=35 if name == "compressed" else 18)
            jobs.append((f"{cid}__{name}", cid, "harmless", name, desc, None, dst))
    base = read_frames(src_dir / cases[args.defect_source]["video_file"])
    other = read_frames(src_dir / cases[args.cut_from]["video_file"])
    for name, (desc, reqs) in DEFECTS.items():
        if only and name not in only:
            continue
        dst = AUG_DIR / f"{Path(cases[args.defect_source]['video_file']).stem}__{name}.mp4"
        print(f"[augment] {args.defect_source} {name}: {desc}", flush=True)
        write_frames(inject(name, base, other), dst)
        jobs.append((f"{args.defect_source}__{name}", args.defect_source, "injected defect", name, desc, reqs, dst))

    # ---- run the unchanged oracle on originals and variants
    perc = vo.load_perceivers()
    try:
        from video_checks.semantic_validator import SemanticModels
        models = SemanticModels()
    except Exception as exc:  # noqa: BLE001
        print(f"semantic models unavailable ({exc}); semantic requirements will be INCONCLUSIVE", flush=True)
        models = None

    def evaluate(case_id: str, video: Path, label: str) -> dict:
        m = copy.deepcopy(manifest)
        m["video_dir"] = str(video.parent.relative_to(ROOT))
        c = copy.deepcopy(cases[case_id])
        c.update({"case_id": label, "video_file": video.name})
        t0 = time.time()
        r = pipeline.evaluate_case(c, m, perc, models, RUN_DIR)
        print(f"[oracle] {label}: {r['scenario_verdict']} in {time.time() - t0:.0f} s", flush=True)
        return r

    originals = {}
    for cid in sorted({j[1] for j in jobs}):
        originals[cid] = evaluate(cid, src_dir / cases[cid]["video_file"], f"{cid}__original")

    rows = []
    for vid, cid, kind, name, desc, reqs, path in jobs:
        r = evaluate(cid, path, vid)
        orig = {k: x["verdict"] for k, x in originals[cid]["requirements"].items()}
        aug = {k: x["verdict"] for k, x in r["requirements"].items()}
        if kind == "harmless":
            flipped = [k for k in orig if is_fail(orig[k]) != is_fail(aug.get(k, ""))]
            holds = not flipped
            expected = "no requirement flips between FAIL and not-FAIL"
            detail = "unchanged" if holds else "flipped: " + ", ".join(f"{k} {orig[k]}->{aug.get(k)}" for k in flipped)
        else:
            missed = [k for k in reqs if not is_fail(aug.get(k, ""))]
            holds = not missed
            expected = " and ".join(reqs) + " become FAIL"
            detail = "detected" if holds else "not detected: " + ", ".join(f"{k}={aug.get(k)}" for k in missed)
            if name in ("ghost", "crossfade"):  # R8 counts only severe ghosting (>= 15% of the frame): report, not required
                detail += f" (R8 ghosting rule: {aug.get('M3-R8')})"
        rows.append({"variant": vid, "source_case": cid, "kind": kind, "augmentation": name, "description": desc,
                     "expected": expected, "relation_holds": holds, "detail": detail,
                     "original_scenario": originals[cid]["scenario_verdict"], "augmented_scenario": r["scenario_verdict"],
                     "original_requirements": orig, "augmented_requirements": aug,
                     "metadata": r.get("metadata", {}).get("status"), "video": str(path.relative_to(ROOT)),
                     "evidence_dir": r.get("evidence_dir")})

    summary = {"variants": len(rows), "relations_holding": sum(r["relation_holds"] for r in rows),
               "harmless": f"{sum(r['relation_holds'] for r in rows if r['kind'] == 'harmless')}/{sum(r['kind'] == 'harmless' for r in rows)} unchanged",
               "injected": f"{sum(r['relation_holds'] for r in rows if r['kind'] != 'harmless')}/{sum(r['kind'] != 'harmless' for r in rows)} detected"}
    report = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "summary": summary,
              "method": "Augmented copies of the Firefly videos are evaluated by the unchanged video oracle. Harmless "
                        "changes must not flip any requirement between FAIL and not-FAIL; injected defects must make "
                        "the covering requirement FAIL.", "results": rows}
    REPORT.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with REPORT.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "kind", "augmentation", "expected", "relation_holds", "detail", "original_scenario", "augmented_scenario"])
        for r in rows:
            w.writerow([r["variant"], r["kind"], r["description"], r["expected"], r["relation_holds"], r["detail"],
                        r["original_scenario"], r["augmented_scenario"]])

    print("\n================ Member 3 augmentation summary ================")
    for r in rows:
        print(f"{r['variant']:28} {r['kind']:16} {'OK  ' if r['relation_holds'] else 'MISS'} {r['detail']}")
    print(f"Harmless changes: {summary['harmless']} · Injected defects: {summary['injected']}")
    print(f"Report: {REPORT.with_suffix('.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
