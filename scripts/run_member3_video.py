"""Member 3 – Adobe Firefly video temporal-continuity automation (CLI).

Modes
-----
validate         (default) evaluate the existing MP4s in evidence/videos/member3. No Firefly
                 credits are used.  Writes evidence/video_validation_report.{json,csv}
                 and, with --run-label, evidence/<label>.{json,csv}.
repeat           run validate twice (Video_Run_1, Video_Run_2), then compare them
                 (evidence/repeatability_report.json) and write the summary reports.
compare          compare two existing run reports (repeatability) without re-running.
reports          rebuild coverage / bug / cost CSVs from existing run reports.
compare-history  POST-HOC: compare a finished automated run with the manual results
                 in evidence/member3_historical_results.json.  The evaluator never
                 reads that file.
generate         Firefly generation through the user's logged-in Chrome (CDP), via
                 scripts/run_member3_video_generation.py.  Without --allow-credits every
                 form is filled but Generate is not clicked (no credits).

Examples
--------
  python scripts/run_member3_video.py validate
  python scripts/run_member3_video.py validate --case M3-V02 --run-label adhoc_v02
  python scripts/run_member3_video.py repeat
  python scripts/run_member3_video.py compare-history --report evidence/Video_Run_1.json
  python scripts/run_member3_video.py generate --start V01 --stop V01 --allow-credits
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # models are cached locally after the first download
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

EVIDENCE = ROOT / "evidence"
MANIFEST = ROOT / "prompts" / "video_continuity" / "manifest.json"
HISTORY = EVIDENCE / "member3_historical_results.json"

PASSING = {"PASS", "PASS (minor)"}


def _load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- validate

def cmd_validate(args) -> dict:
    from video_checks.pipeline import run_suite
    report = run_suite(run_label=args.run_label, case_ids=args.case or None, write_latest=not args.no_latest,
                       video_dir=args.video_dir)
    s = report["summary"]
    print(json.dumps(s, indent=2))
    print(f"wall time: {report['run']['wall_seconds']} s")
    return report


# ----------------------------------------------------------------------------- repeatability

def compare_runs(a: dict, b: dict) -> dict:
    ra = {r["case_id"]: r for r in a["results"]}
    rb = {r["case_id"]: r for r in b["results"]}
    rows, same_req, total_req, same_sv = [], 0, 0, 0
    for cid in ra:
        if cid not in rb:
            continue
        x, y = ra[cid], rb[cid]
        same_media = x.get("media", {}).get("sha256") == y.get("media", {}).get("sha256")
        sv_eq = x["scenario_verdict"] == y["scenario_verdict"]
        same_sv += sv_eq
        diffs = []
        for rid, rx in x["requirements"].items():
            ry = y["requirements"].get(rid, {})
            total_req += 1
            if rx["verdict"] == ry.get("verdict"):
                same_req += 1
            else:
                diffs.append({"requirement": rid, "run_1": rx["verdict"], "run_2": ry.get("verdict"),
                              "reason_1": rx["reason"], "reason_2": ry.get("reason")})
        tx, ty = x.get("temporal", {}), y.get("temporal", {})
        rows.append({
            "case_id": cid, "same_video_sha256": same_media,
            "scenario_verdict_run_1": x["scenario_verdict"], "scenario_verdict_run_2": y["scenario_verdict"],
            "scenario_verdict_identical": sv_eq, "requirement_differences": diffs,
            "ghost_frame_count": [tx.get("ghost_frame_count"), ty.get("ghost_frame_count")],
            "ssim_min": [tx.get("ssim", {}).get("min"), ty.get("ssim", {}).get("min")],
            "seconds": [x["timings_s"]["total"], y["timings_s"]["total"]],
        })
    n = len(rows)
    return {
        "run_1": {"label": a["run"]["label"], "started_utc": a["run"]["started_utc"], "wall_seconds": a["run"]["wall_seconds"]},
        "run_2": {"label": b["run"]["label"], "started_utc": b["run"]["started_utc"], "wall_seconds": b["run"]["wall_seconds"]},
        "videos_compared": n,
        "scenario_verdict_agreement": f"{same_sv}/{n}",
        "requirement_verdict_agreement": f"{same_req}/{total_req}",
        "fully_repeatable": same_sv == n and same_req == total_req,
        "same_thresholds": a["thresholds"] == b["thresholds"],
        "same_decision_rules": a["decision_rules"] == b["decision_rules"],
        "same_manifest": a["run"]["manifest_sha256"] == b["run"]["manifest_sha256"],
        "note": "Both runs re-decode every frame and re-run every model from scratch on the same MP4 files. "
                "Differences, if any, come from non-deterministic GPU/MPS kernels and are listed per requirement.",
        "cases": rows,
    }


def cmd_repeat(args) -> None:
    from video_checks.pipeline import run_suite
    labels = (args.labels or "Video_Run_1,Video_Run_2").split(",")
    reports = []
    for i, label in enumerate(labels):
        print(f"===== {label} =====", flush=True)
        reports.append(run_suite(run_label=label, write_latest=(i == len(labels) - 1)))
    rep = compare_runs(reports[0], reports[1])
    (EVIDENCE / "repeatability_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: rep[k] for k in ("scenario_verdict_agreement", "requirement_verdict_agreement", "fully_repeatable")}, indent=2))
    write_reports(reports)


def cmd_compare(args) -> None:
    a, b = _load(args.run_1), _load(args.run_2)
    rep = compare_runs(a, b)
    out = args.out or EVIDENCE / "repeatability_report.json"
    out.write_text(json.dumps(rep, indent=2))
    print(f"-> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    print(json.dumps({k: rep[k] for k in ("scenario_verdict_agreement", "requirement_verdict_agreement", "fully_repeatable")}, indent=2))


# ----------------------------------------------------------------------------- summary reports

def write_reports(reports: list[dict]) -> None:
    manifest = _load(MANIFEST)
    req_out = {k: v["output"] for k, v in manifest["requirements"].items()}
    last = reports[-1]

    # 3-D coverage: context x input x output, per case and requirement (from the last run)
    with (EVIDENCE / "member3_coverage_report.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "scenario", "context", "context_name", "inputs", "requirement", "output_class",
                    "output_name", "executed", "verdict", "automated", "complexity_score", "complexity_level"])
        cases = {c["case_id"]: c for c in manifest["cases"]}
        for r in last["results"]:
            c = cases[r["case_id"]]
            for rid in c["requirements"]:
                x = r["requirements"].get(rid, {})
                oc = req_out[rid]
                w.writerow([r["case_id"], r["scenario"], c["context"], manifest["contexts"][c["context"]],
                            " ".join(c["inputs"]), rid, oc, manifest["outputs"].get(oc, oc),
                            bool(x), x.get("verdict", "NOT RUN"), "yes", c["complexity"]["score"], c["complexity"]["level"]])

    # automatically detected defects (from the last run)
    with (EVIDENCE / "member3_bug_report.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["defect_id", "run_label", "case_id", "scenario", "requirement", "output_class", "severity",
                    "timestamps_s", "description", "evidence_dir", "detected_by"])
        for r in last["results"]:
            for d in r["defects"]:
                w.writerow([d["defect_id"], last["run"]["label"], d["case_id"], d["scenario"], d["requirement"],
                            req_out.get(d["requirement"]), d["severity"], ";".join(map(str, d["timestamps_s"])),
                            d["description"], d["evidence_dir"], "automated oracle (no manual review)"])

    # automation cost: measured run times + one-off costs
    with (EVIDENCE / "member3_automation_cost.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_label", "case_id", "frames_processed", "perception_s", "semantic_s", "dense_windows_s",
                    "total_s", "firefly_credits_used", "manual_review_minutes"])
        for rep in reports:
            for r in rep["results"]:
                t = r["timings_s"]
                w.writerow([rep["run"]["label"], r["case_id"], r.get("frames_processed"), t.get("perception"),
                            t.get("semantic"), t.get("dense_windows"), t.get("total"), 0, 0])
            w.writerow([rep["run"]["label"], "TOTAL (wall, incl. model load "
                        f"{rep['run']['model_load_seconds']} s)", sum(r.get("frames_processed") or 0 for r in rep["results"]),
                        "", "", "", rep["run"]["wall_seconds"], 0, 0])
    print("wrote member3_coverage_report.csv, member3_bug_report.csv, member3_automation_cost.csv")


def cmd_reports(args) -> None:
    write_reports([_load(p) for p in args.reports])


# ----------------------------------------------------------------------------- post-hoc history comparison

def cmd_compare_history(args) -> None:
    rep = _load(args.report)
    hist = _load(HISTORY)["cases"]
    rows, agree, n = [], 0, 0
    for r in rep["results"]:
        h = hist.get(r["case_id"])
        if not h:
            continue
        n += 1
        auto = r["scenario_verdict"]
        auto_bin = "PASS" if auto in PASSING else ("FAIL" if auto == "FAIL" else auto)
        match = auto_bin == h["result"]
        agree += match
        auto_fail_reqs = sorted(k for k, x in r["requirements"].items() if x["verdict"] == "FAIL")
        rows.append({
            "case_id": r["case_id"], "manual_result": h["result"], "manual_bugs": h["bugs"],
            "automated_scenario_verdict": auto, "agreement": "agree" if match else
            ("automation undecided" if auto_bin in ("INCONCLUSIVE", "BLOCKED") else "disagree"),
            "manual_requirements_implicated": h["requirements_implicated"],
            "automated_fail_requirements": auto_fail_reqs,
            "requirement_overlap": sorted(set(auto_fail_reqs) & set(h["requirements_implicated"])),
            "automated_inconclusive_requirements": sorted(k for k, x in r["requirements"].items() if x["verdict"] == "INCONCLUSIVE"),
        })
    out = {"report": str(args.report), "run_label": rep["run"]["label"],
           "note": "Computed after the automated run finished; historical results were not evaluator inputs.",
           "scenario_agreement": f"{agree}/{n}",
           "disagreements": [x["case_id"] for x in rows if x["agreement"] == "disagree"],
           "automation_undecided": [x["case_id"] for x in rows if x["agreement"] == "automation undecided"],
           "cases": rows}
    path = EVIDENCE / "member3_history_comparison.json"
    path.write_text(json.dumps(out, indent=2))
    for x in rows:
        print(f"{x['case_id']:10s} manual={x['manual_result']:5s} auto={x['automated_scenario_verdict']:13s} "
              f"{x['agreement']:21s} auto-FAIL={x['automated_fail_requirements']} manual={x['manual_requirements_implicated']}")
    print(f"scenario agreement {out['scenario_agreement']} -> {path.relative_to(ROOT)}")


# ----------------------------------------------------------------------------- live generation

def cmd_generate(args) -> None:
    """Delegate to the Member-2-style generation runner."""
    cmd = [sys.executable, str(ROOT / "scripts" / "run_member3_video_generation.py"), "--cdp", args.cdp,
           "--start", args.start, "--stop", args.stop]
    if args.allow_credits:
        cmd.append("--allow-credits")
    print(" ".join(cmd))
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    if rc == 0 and args.allow_credits and args.validate_after:
        from video_checks.pipeline import run_suite
        run_suite(run_label=args.run_label or "generated_validation", write_latest=False,
                  video_dir="evidence/videos/member3/generated")
    sys.exit(rc)


# ----------------------------------------------------------------------------- CLI

def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode")

    v = sub.add_parser("validate", help="evaluate existing MP4s (default, no credits)")
    v.add_argument("--case", action="append", help="case id, e.g. M3-V02 (repeatable)")
    v.add_argument("--run-label", help="also write evidence/<label>.json/.csv")
    v.add_argument("--no-latest", action="store_true", help="do not overwrite evidence/video_validation_report.*")
    v.add_argument("--video-dir", help="folder with the MP4s (default from the manifest: evidence/videos/member3)")

    r = sub.add_parser("repeat", help="two full runs + repeatability comparison")
    r.add_argument("--labels", help="comma-separated run labels (default Video_Run_1,Video_Run_2)")

    c = sub.add_parser("compare", help="compare two existing run reports")
    c.add_argument("run_1", type=Path)
    c.add_argument("run_2", type=Path)
    c.add_argument("--out", type=Path, help="output file (default evidence/repeatability_report.json)")

    rp = sub.add_parser("reports", help="rebuild coverage/bug/cost CSVs from run reports")
    rp.add_argument("reports", type=Path, nargs="+")

    h = sub.add_parser("compare-history", help="post-hoc comparison with the manual execution log")
    h.add_argument("--report", type=Path, default=EVIDENCE / "Video_Run_1.json")

    g = sub.add_parser("generate", help="LIVE Firefly generation (consumes credits)")
    g.add_argument("--start", default="V01")
    g.add_argument("--stop", default="V07")
    g.add_argument("--cdp", default="http://127.0.0.1:9222")
    g.add_argument("--allow-credits", action="store_true")
    g.add_argument("--validate-after", action="store_true")
    g.add_argument("--run-label")

    args = p.parse_args(argv)
    if args.mode in (None, "validate"):
        if args.mode is None:
            args = p.parse_args(["validate", *(argv or sys.argv[1:])])
        cmd_validate(args)
    elif args.mode == "repeat":
        cmd_repeat(args)
    elif args.mode == "compare":
        cmd_compare(args)
    elif args.mode == "reports":
        cmd_reports(args)
    elif args.mode == "compare-history":
        cmd_compare_history(args)
    elif args.mode == "generate":
        cmd_generate(args)


if __name__ == "__main__":
    main()
