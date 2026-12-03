"""Member 3 end-to-end validation pipeline: MP4 -> measurements -> verdicts -> reports.

    from video_checks.pipeline import run_suite
    report = run_suite(run_label="Video_Run_1")

Writes (all under evidence/):
  video_validation_report.json / .csv      latest run
  <run_label>.json / .csv                  per-run copy (e.g. Video_Run_1)
  video_runs/<run_label>/<case_id>/        per-case evidence (contact sheets, frames.csv, case_result.json)
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from video_checks import decision, temporal_continuity as tc, video_oracle as vo

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "prompts" / "video_continuity" / "manifest.json"
EVIDENCE = ROOT / "evidence"


def load_manifest(path: Path = MANIFEST) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def _contact_sheet(frames: list[np.ndarray], labels: list[str], path: Path, cols: int = 6, width: int = 320) -> None:
    if not frames:
        return
    tiles = []
    for f, lab in zip(frames, labels):
        h = int(f.shape[0] * width / f.shape[1])
        t = cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (width, 22), (0, 0, 0), -1)
        cv2.putText(t, lab, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    blank = np.zeros_like(tiles[0])
    while len(tiles) % cols:
        tiles.append(blank)
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def _write_frames_csv(res: dict, path: Path) -> None:
    cols = ["i", "t_s", "persons", "student_track", "student_cx", "student_h", "lavender", "face_sim", "facing",
            "shoulder_torso_ratio", "backpack_yolo", "book_yolo", "lavender_persons", "ssim_prev"]
    ssim_every = res["temporal"]["ssim"].get("_full", [])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for fr in res["frames"]:
            row = dict(fr)
            row["t_s"] = round(fr["i"] / res["fps"], 4)
            if ssim_every:
                row["ssim_prev"] = ssim_every[fr["i"]]
            w.writerow(row)


def _semantic(models, case: dict, res: dict, refs_small: list[np.ndarray]) -> dict:
    from video_checks import semantic_validator as sv
    if models is None:
        return {"error": "semantic models not loaded"}
    out: dict = {}
    t0 = time.time()
    try:
        frames = res["_frames_small"]
        ref_crops = [c for c in (sv.student_crop(im, box) for im, box in refs_small) if c is not None]
        out["attributes"] = sv.attribute_timelines(models, frames, res["frames"], ref_crops, res["fps"],
                                                   last_anchor=bool(case.get("last_frame")))
        out["scene"] = sv.scene_timeline(models, frames, res["fps"])
        out["action_order"] = sv.action_order(models, frames, res["fps"], case["action_phrases"],
                                              case.get("contrast_phrases"))
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc(limit=3)
    out["seconds"] = round(time.time() - t0, 2)
    return out


def _fused_object_events(res: dict, sem: dict, case: dict) -> list[dict]:
    evs = []
    for obj in case.get("required_objects", []):
        ykey, ckey = {"backpack": ("backpack_yolo", "black_backpack"), "notebook": ("book_yolo", "notebook_in_hand")}[obj]
        seq = decision._object_timeline(res, sem, ykey, ckey)
        evs += vo.object_events(seq, res["fps"], obj)
    return evs


def _defects(case: dict, reqs: dict, case_dir: Path) -> list[dict]:
    out = []
    for rid, r in reqs.items():
        if r["verdict"] != decision.FAIL:
            continue
        out.append({
            "defect_id": f"AUTO-{case['case_id']}-{rid}",
            "case_id": case["case_id"],
            "scenario": case["scenario"],
            "requirement": rid,
            "output_class": None,
            "severity": "Major",
            "description": r["reason"],
            "timestamps_s": r["timestamps_s"],
            "evidence_dir": _rel(case_dir),
        })
    return out


def evaluate_case(case: dict, manifest: dict, perc, models, run_dir: Path) -> dict:
    settings = manifest["generation_settings"]
    video = ROOT / manifest["video_dir"] / case["video_file"]
    ref_dir = ROOT / manifest["reference_dir"]
    expected = {"width": settings["expected_width"], "height": settings["expected_height"], "fps": settings["fps"],
                "duration_s": case["duration_s"]}
    case_dir = run_dir / case["case_id"]
    case_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    prompt_text = (ROOT / case["prompt_file"]).read_text(encoding="utf-8")
    res = vo.analyse_video(perc, case, video, ref_dir, expected)
    base = {"case_id": case["case_id"], "scenario": case["scenario"], "title": case["title"], "context": case["context"],
            "inputs": case["inputs"], "requirements_applicable": case["requirements"],
            "prompt_file": case["prompt_file"], "prompt_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
            "video_file": _rel(video), "reference_frames": {k: case.get(k) for k in ("first_frame", "last_frame")},
            "complexity": case["complexity"], "evidence_dir": _rel(case_dir)}
    if not res.get("exists") or "temporal" not in res:
        reqs = decision.decide(case, res, {}, [])
        meta = res.get("metadata", {"status": "BLOCKED" if not res.get("exists") else "FAIL"})
        verdict = decision.BLOCKED if not res.get("exists") else decision.FAIL
        out = {**base, "media": {k: res.get(k) for k in ("exists", "reason", "decode_error")}, "metadata": meta,
               "requirements": reqs, "scenario_verdict": verdict, "defects": _defects(case, reqs, case_dir),
               "timings_s": {"total": round(time.time() - t0, 2)}}
        (case_dir / "case_result.json").write_text(json.dumps(out, indent=2, default=str))
        return out

    frames_small = res["_frames_small"]
    refs_small = []
    for key in ("first_frame", "last_frame"):
        if case.get(key):
            r = vo.reference_student(perc, ref_dir / case[key])
            if r.get("student_box") is not None:
                refs_small.append((r["small"], r["student_box"]))
    sem = _semantic(models, case, res, refs_small)
    res["objects"]["fused_events"] = _fused_object_events(res, sem, case) if "error" not in sem else res["objects"]["events"]

    # dense every-frame analysis around suspicious windows
    t_dense = time.time()
    grays = [tc.to_analysis_gray(f) for f in frames_small]
    windows = vo.suspicious_windows(res)
    dense = []
    for wi, w in enumerate(windows):
        d = tc.dense_window_analysis(grays, res["fps"], w["start_frame"], w["end_frame"])
        d.update({"window": wi + 1, "reasons": w["reasons"]})
        sheet = case_dir / f"window_{wi + 1:02d}_{w['start_s']:.2f}-{w['end_s']:.2f}s.jpg"
        idx = list(range(w["start_frame"], w["end_frame"] + 1))
        _contact_sheet([frames_small[i] for i in idx], [f"t={i / res['fps']:.3f}s f{i}" for i in idx], sheet)
        d["contact_sheet"] = _rel(sheet)
        dense.append(d)
    dense_s = round(time.time() - t_dense, 2)

    reqs = decision.decide(case, res, sem, dense)
    verdict = decision.scenario_verdict(res["metadata"]["status"], reqs)

    # evidence: timeline contact sheet (every 0.5 s), per-frame CSV
    step = max(1, int(res["fps"] / 2))
    idx = list(range(0, res["n_frames"], step)) + [res["n_frames"] - 1]
    _contact_sheet([frames_small[i] for i in idx], [f"t={i / res['fps']:.2f}s" for i in idx], case_dir / "timeline.jpg")
    _write_frames_csv(res, case_dir / "frames.csv")
    res["temporal"]["ssim"].pop("_full", None)

    for k in ("_frames_small",):
        res.pop(k, None)
    sem_clean = json.loads(json.dumps(sem, default=str))
    for a in sem_clean.get("attributes", {}).get("attributes", {}).values():
        a.pop("per_frame", None)
    out = {
        **base,
        "media": {"sha256": res["sha256"], "size_bytes": res["size_bytes"], "ffprobe": res["ffprobe"],
                  "ffmpeg_decode": res["ffmpeg_decode"], "decoded_frames": res["decoded_frames"]},
        "metadata": res["metadata"],
        "reference_adherence": res["reference_adherence"],
        "measurements": {k: res[k] for k in ("identity", "student_tracking", "pose", "objects")},
        "temporal": res["temporal"],
        "semantic": sem_clean,
        "dense_windows": [{k: d[k] for k in ("window", "reasons", "start_frame", "end_frame", "min_ssim", "fine_ghost_events", "contact_sheet")}
                          for d in dense],
        "requirements": reqs,
        "scenario_verdict": verdict,
        "defects": _defects(case, reqs, case_dir),
        "evidence_files": sorted(_rel(p) for p in case_dir.iterdir()),
        "timings_s": {"perception": res["timings_s"]["perception"], "semantic": sem.get("seconds"),
                      "dense_windows": dense_s, "total": round(time.time() - t0, 2)},
        "frames_processed": res["n_frames"],
    }
    (case_dir / "case_result.json").write_text(json.dumps({**out, "dense_detail": dense}, indent=2, default=str))
    return out


def duration_comparison(results: list[dict], manifest: dict) -> dict:
    grp = manifest["duration_group"]["V7"]["variants"]
    by_id = {r["case_id"]: r for r in results}
    rows = []
    for dur, cid in sorted(grp.items(), key=lambda kv: int(kv[0])):
        r = by_id.get(cid)
        if not r or "temporal" not in r:
            rows.append({"duration_s": int(dur), "case_id": cid, "status": "BLOCKED"})
            continue
        t = r["temporal"]
        ghosts = len(t["crossfade_events"]) + sum(len(d["fine_ghost_events"]) for d in r.get("dense_windows", []))
        rows.append({
            "duration_s": int(dur), "case_id": cid,
            "ghost_frame_count": t["ghost_frame_count"], "ghost_events": ghosts,
            "min_blend_ratio": t["min_blend_ratio"], "ssim_min": t["ssim"]["min"],
            "median_flow_px": t["optical_flow"]["median_flow_px"],
            "R3": r["requirements"].get("M3-R3", {}).get("verdict"),
            "R4": r["requirements"].get("M3-R4", {}).get("verdict"),
            "R8": r["requirements"].get("M3-R8", {}).get("verdict"),
            "R9": r["requirements"].get("M3-R9", {}).get("verdict") if cid != "M3-V06" else
                  decision.r9_duration(r["requirements"])["verdict"],
            "scenario_verdict": r["scenario_verdict"],
        })
    ok = [x for x in rows if "ghost_frame_count" in x]
    gf = [x["ghost_frame_count"] for x in ok]
    return {
        "variants": rows,
        "ghost_frames_non_increasing_with_duration": all(a >= b for a, b in zip(gf, gf[1:])) if len(gf) > 1 else None,
        "durations_passing_R9": [x["duration_s"] for x in ok if x.get("R9") == "PASS"],
        "note": "8 s variant is the V6 output (evaluated once as M3-V06, not double-counted).",
    }


def _summary(results: list[dict]) -> dict:
    sv = [r["scenario_verdict"] for r in results]
    req_counts: dict[str, int] = {}
    for r in results:
        for x in r["requirements"].values():
            req_counts[x["verdict"]] = req_counts.get(x["verdict"], 0) + 1
    return {"videos": len(results), "scenario_verdicts": {k: sv.count(k) for k in sorted(set(sv))},
            "requirement_verdicts": req_counts,
            "defects": sum(len(r["defects"]) for r in results)}


def write_csv(report: dict, path: Path) -> None:
    cols = ["run_label", "started_utc", "case_id", "scenario", "context", "requirement", "output_class", "verdict",
            "reason", "timestamps_s", "scenario_verdict", "metadata_status", "video_sha256", "case_seconds"]
    outs = load_manifest()["requirements"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in report["results"]:
            for rid, x in r["requirements"].items():
                w.writerow({"run_label": report["run"]["label"], "started_utc": report["run"]["started_utc"],
                            "case_id": r["case_id"], "scenario": r["scenario"], "context": r["context"],
                            "requirement": rid, "output_class": outs[rid]["output"], "verdict": x["verdict"],
                            "reason": x["reason"], "timestamps_s": ";".join(str(t) for t in x["timestamps_s"]),
                            "scenario_verdict": r["scenario_verdict"], "metadata_status": r["metadata"].get("status"),
                            "video_sha256": r.get("media", {}).get("sha256"), "case_seconds": r["timings_s"]["total"]})


def run_suite(run_label: str | None = None, case_ids: list[str] | None = None, write_latest: bool = True,
              manifest_path: Path = MANIFEST, video_dir: str | None = None) -> dict:
    manifest = load_manifest(manifest_path)
    if video_dir:  # e.g. freshly generated videos in evidence/videos/member3/generated
        manifest["video_dir"] = video_dir
    label = run_label or "adhoc_" + datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = EVIDENCE / "video_runs" / label
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    t0 = time.time()
    perc = vo.load_perceivers()
    models, model_error = None, None
    t_load = time.time()
    try:
        from video_checks.semantic_validator import SemanticModels
        models = SemanticModels()
    except Exception as exc:  # noqa: BLE001
        model_error = f"{type(exc).__name__}: {exc}"
    load_s = round(time.time() - t_load, 2)
    cases = [c for c in manifest["cases"] if not case_ids or c["case_id"] in case_ids]
    results = []
    for c in cases:
        print(f"[{label}] {c['case_id']} ({c['video_file']}) ...", flush=True)
        r = evaluate_case(c, manifest, perc, models, run_dir)
        print(f"[{label}] {c['case_id']} -> {r['scenario_verdict']} "
              f"({', '.join(f'{k}:{v['verdict']}' for k, v in r['requirements'].items())}) in {r['timings_s']['total']} s", flush=True)
        results.append(r)
    import video_checks.semantic_validator as sv
    report = {
        "suite": manifest["suite"],
        "run": {
            "label": label, "started_utc": started.isoformat(timespec="seconds"),
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "wall_seconds": round(time.time() - t0, 2), "model_load_seconds": load_s,
            "mode": "existing-video validation (no Firefly credits consumed)",
            "host": {"platform": platform.platform(), "machine": platform.machine(), "python": sys.version.split()[0]},
            "libraries": {**perc.versions, **(models.versions if models else {"semantic_models_error": model_error})},
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "external_ai_apis_used": False,
            "historical_labels_used": False,
        },
        "thresholds": {"temporal": tc.THRESHOLDS, "dense": tc.DENSE_THRESHOLDS, "perception": vo.PERCEPTION_THRESHOLDS,
                       "semantic": sv.SEMANTIC_THRESHOLDS},
        "decision_rules": decision.DECISION_RULES,
        "summary": _summary(results),
        "duration_comparison": duration_comparison(results, manifest) if not case_ids else None,
        "results": results,
    }
    report = json.loads(json.dumps(report, default=lambda o: list(o) if isinstance(o, tuple) else str(o)))
    if run_label:
        (EVIDENCE / f"{label}.json").write_text(json.dumps(report, indent=2))
        write_csv(report, EVIDENCE / f"{label}.csv")
    if write_latest:
        (EVIDENCE / "video_validation_report.json").write_text(json.dumps(report, indent=2))
        write_csv(report, EVIDENCE / "video_validation_report.csv")
    return report
