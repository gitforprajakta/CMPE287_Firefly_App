"""Export the Member 3 test design and automated results as AiTestAgent import files.

    python scripts/export_member3_aitestagent.py [--report evidence/Video_Run_1.json]

Writes aitestagent/member3/:
  context_model.csv, input_model.csv, output_model.csv   3-D model (C8-C11, I1-I6, O1-O6)
  decision_table.csv                                      requirement rules -> verdicts
  test_cases.csv                                          one row per case x requirement (traceability)
  test_data.csv                                           prompt / frames / settings per case
  test_results.csv                                        automated verdicts from the given run report
Everything is derived from prompts/video_continuity/manifest.json and the run report, so the
files never drift from what the Python automation actually executes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "aitestagent" / "member3"


def _w(name: str, header: list[str], rows) -> None:
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote aitestagent/member3/{name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, default=ROOT / "evidence" / "Video_Run_1.json")
    args = ap.parse_args()
    from video_checks.decision import DECISION_RULES
    m = json.loads((ROOT / "prompts/video_continuity/manifest.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)

    _w("context_model.csv", ["id", "name", "cases"],
       [[k, v, " ".join(c["case_id"] for c in m["cases"] if c["context"] == k)] for k, v in m["contexts"].items()])
    in_classes: dict[str, set] = {}
    for c in m["cases"]:
        for i, cls in c.get("input_classes", {}).items():
            in_classes.setdefault(i, set()).add(cls)
    _w("input_model.csv", ["id", "name", "observed_classes"],
       [[k, v, "; ".join(sorted(in_classes.get(k, [])))] for k, v in m["inputs"].items()])
    _w("output_model.csv", ["id", "name", "requirements"],
       [[k, v, " ".join(r for r, x in m["requirements"].items() if k in x["output"])] for k, v in m["outputs"].items()])
    _w("decision_table.csv", ["requirement", "requirement_text", "output_class", "automated_rule",
                              "verdicts"],
       [[r, x["text"], x["output"], DECISION_RULES[r], "PASS | PASS (minor) | FAIL | INCONCLUSIVE | BLOCKED"]
        for r, x in m["requirements"].items()])
    _w("test_cases.csv", ["test_case_id", "case_id", "scenario", "title", "context", "inputs", "requirement",
                          "output_class", "expected_behavior", "complexity_score", "complexity_level", "automation"],
       [[f"{c['case_id']}-{r}", c["case_id"], c["scenario"], c["title"], c["context"], " ".join(c["inputs"]), r,
         m["requirements"][r]["output"], c["expected_behavior"], c["complexity"]["score"], c["complexity"]["level"],
         f"tests/test_video_continuity.py::test_requirement[{r}-*-{c['case_id']}]"]
        for c in m["cases"] for r in c["requirements"]])
    s = m["generation_settings"]
    _w("test_data.csv", ["case_id", "prompt_file", "prompt", "first_frame", "last_frame", "video_file", "model",
                         "duration_s", "resolution", "aspect_ratio", "fps", "audio"],
       [[c["case_id"], c["prompt_file"], (ROOT / c["prompt_file"]).read_text(encoding="utf-8").strip(),
         c.get("first_frame") or "", c.get("last_frame") or "", c["video_file"], s["model"], c["duration_s"],
         f"{s['expected_width']}x{s['expected_height']}", "16:9", s["fps"], "off"] for c in m["cases"]])
    if args.report.is_file():
        rep = json.loads(args.report.read_text(encoding="utf-8"))
        _w("test_results.csv", ["test_case_id", "run_label", "executed_utc", "verdict", "reason", "timestamps_s",
                                "evidence_dir"],
           [[f"{r['case_id']}-{rid}", rep["run"]["label"], rep["run"]["started_utc"], x["verdict"], x["reason"],
             ";".join(map(str, x["timestamps_s"])), r["evidence_dir"]]
            for r in rep["results"] for rid, x in r["requirements"].items()])
    else:
        print(f"no report at {args.report}; test_results.csv not written")


if __name__ == "__main__":
    main()
