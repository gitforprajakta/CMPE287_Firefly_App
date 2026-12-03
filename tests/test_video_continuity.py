"""Member 3 – Adobe Firefly video temporal-continuity tests (V1..V7).

One parameterised test per (video, check).  The oracle in video_checks/ decodes every
frame of each MP4 and produces requirement-level verdicts; these tests assert on them.

Verdict -> pytest outcome
    PASS / PASS (minor) / N/A  -> passed
    FAIL                       -> failed  (a defect in the generated video)
    INCONCLUSIVE / BLOCKED     -> skipped with the reason (never reported as a pass)

Source of results
    default            run the full oracle once per session (~3 min on Apple M-series)
    M3_REPORT=<path>   assert on an existing run report instead, e.g.
                       M3_REPORT=evidence/Video_Run_1.json pytest tests/test_video_continuity.py

Evidence (case_result.json, frames.csv, timeline and dense-window contact sheets) is written
under evidence/video_runs/<label>/<case>/ before any assertion runs, so it survives failures.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "prompts" / "video_continuity" / "manifest.json").read_text(encoding="utf-8"))
CASES = MANIFEST["cases"]
CASE_IDS = [c["case_id"] for c in CASES]
PASSING = {"PASS", "PASS (minor)", "N/A"}

REQ_TESTS = [
    ("M3-R1", "identity"),
    ("M3-R2", "appearance"),
    ("M3-R3", "action_sequence"),
    ("M3-R4", "temporal_continuity"),
    ("M3-R5", "natural_motion"),
    ("M3-R6", "environment"),
    ("M3-R7", "object_persistence"),
    ("M3-R8", "visual_artifacts"),
    ("M3-R9", "duration_robustness"),
]


@pytest.fixture(scope="session")
def report() -> dict:
    path = os.environ.get("M3_REPORT")
    if path:
        return json.loads((ROOT / path).read_text(encoding="utf-8"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from video_checks.pipeline import run_suite
    return run_suite(run_label=os.environ.get("M3_RUN_LABEL", "pytest_run"), write_latest=True)


@pytest.fixture(scope="session")
def results(report) -> dict:
    return {r["case_id"]: r for r in report["results"]}


def _assert_verdict(item: dict, what: str) -> None:
    verdict, reason = item["verdict"], item["reason"]
    ts = item.get("timestamps_s") or []
    msg = f"{what}: {verdict} – {reason}" + (f" @ {ts} s" if ts else "")
    if verdict in PASSING:
        return
    if verdict in ("INCONCLUSIVE", "BLOCKED"):
        pytest.skip(msg)
    pytest.fail(msg, pytrace=False)


# ----------------------------------------------------------------------------- media

@pytest.mark.parametrize("case_id", CASE_IDS)
def test_media_present_and_decoded(results, case_id):
    r = results[case_id]
    media = r.get("media", {})
    assert media.get("sha256"), f"{case_id}: media missing ({media.get('reason')})"
    assert media.get("decoded_frames") == r["frames_processed"], "not every frame was analysed"
    assert media["ffmpeg_decode"]["ok"], media["ffmpeg_decode"]


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_metadata(results, case_id):
    m = results[case_id]["metadata"]
    bad = {k: c for k, c in m.get("checks", {}).items() if not c["pass"]}
    assert m["status"] == "PASS", f"{case_id}: metadata checks failed: {bad}"


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_reference_frame_adherence(results, case_id):
    """Reference frames must be readable and the output must start on the first frame.

    Uses the same NCC >= 0.50 limit as the M3-R3 end-state rule (the last frame is judged in R3)."""
    ra = results[case_id].get("reference_adherence") or {}
    applicable = {k: x for k, x in ra.items() if x.get("applicable")}
    assert applicable, f"{case_id}: no reference frame recorded"
    unreadable = [k for k, x in applicable.items() if not x.get("readable")]
    assert not unreadable, f"{case_id}: unreadable reference frame(s) {unreadable}"
    first = applicable.get("first_frame")
    assert first and first["ncc"] >= 0.50, f"{case_id}: first video frame does not match the reference (NCC {first and first['ncc']})"


# ----------------------------------------------------------------------------- requirements

@pytest.mark.parametrize("req,name", REQ_TESTS, ids=[f"{r}-{n}" for r, n in REQ_TESTS])
@pytest.mark.parametrize("case_id", CASE_IDS)
def test_requirement(results, case_id, req, name):
    case = next(c for c in CASES if c["case_id"] == case_id)
    if req not in case["requirements"]:
        pytest.skip(f"{req} is not applicable to {case_id} (Deliverable 2A Table M3-1)")
    _assert_verdict(results[case_id]["requirements"][req], f"{case_id} {req} {name}")


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_scenario_verdict(results, case_id):
    r = results[case_id]
    worst = {k: x["verdict"] for k, x in r["requirements"].items() if x["verdict"] not in PASSING}
    _assert_verdict({"verdict": r["scenario_verdict"], "reason": f"non-passing requirements: {worst}",
                     "timestamps_s": []}, f"{case_id} scenario")


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_every_frame_analysed_and_evidence_written(results, case_id):
    r = results[case_id]
    assert r["frames_processed"] == round(r["metadata"]["checks"]["duration"]["expected"] * 24)
    ev = ROOT / r["evidence_dir"]
    for f in ("case_result.json", "frames.csv", "timeline.jpg"):
        assert (ev / f).is_file(), f"missing evidence {ev / f}"


# ----------------------------------------------------------------------------- V7 duration stress

def test_duration_comparison(report):
    dc = report.get("duration_comparison")
    if not dc:
        pytest.skip("duration comparison only produced for a full run")
    rows = {r["duration_s"]: r for r in dc["variants"]}
    assert set(rows) == {4, 6, 8}, "4/6/8 s variants must all be evaluated"
    failing = [d for d, r in rows.items() if r.get("R9") == "FAIL"]
    undecided = [d for d, r in rows.items() if r.get("R9") not in ("PASS", "FAIL")]
    if failing:
        pytest.fail(f"duration robustness fails at {failing} s: "
                    f"{ {d: (rows[d]['R3'], rows[d]['R4'], rows[d]['R8']) for d in failing} }", pytrace=False)
    if undecided:
        pytest.skip(f"duration robustness undecided at {undecided} s")


def test_run_is_independent(report):
    run = report["run"]
    assert run["external_ai_apis_used"] is False
    assert run["historical_labels_used"] is False
