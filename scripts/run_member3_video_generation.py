"""Run the Member 3 video prompts (V1–V7) through the Firefly Generate Video browser client.

Same structure as scripts/run_member2_classroom.py: for each case it calls
`python -m firefly_client.video_browser` with the prompt file and the start/end frames named in the
Member 3 execution log, copies the newest download to a canonical name and writes
generation_manifest.json.

Frames (from prompts/video_continuity/manifest.json, = the execution log):
  V1 first frame only · V2–V6 first + last · V7 4 s / 6 s use the V6 frames (8 s = V6 output)

  ./scripts/start_chrome_for_firefly_video.sh          # sign in yourself
  python scripts/run_member3_video_generation.py --login-only
  python scripts/run_member3_video_generation.py --start V01 --stop V01            # dry run, no credits
  python scripts/run_member3_video_generation.py --start V01 --stop V07 --allow-credits

Outputs go to evidence/videos/member3/generated/ so the evaluated videos in
evidence/videos/member3/ are never overwritten.  Validate them afterwards with
  python scripts/run_member3_video.py validate --video-dir evidence/videos/member3/generated
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "prompts" / "video_continuity" / "manifest.json"
FRAMES = ROOT / "evidence" / "videos" / "member3" / "reference_frames"
OUTPUT_DIR = ROOT / "evidence" / "videos" / "member3" / "generated"


def _order(case_id: str) -> str:
    return case_id.replace("M3-", "")  # V01 … V06, V07-4s, V07-6s


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Member 3 video cases in Firefly.")
    ap.add_argument("--cdp", default="http://127.0.0.1:9222")
    ap.add_argument("--start", default="V01")
    ap.add_argument("--stop", default="V07")
    ap.add_argument("--login-only", action="store_true")
    ap.add_argument("--allow-credits", action="store_true",
                    help="click Generate (consumes Adobe credits); without it every form is filled but not submitted")
    args = ap.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = [sys.executable, "-m", "firefly_client.video_browser", "--cdp", args.cdp]
    if args.login_only:
        return subprocess.run(client + ["--login-only"], cwd=ROOT).returncode

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    selected = [c for c in manifest["cases"] if args.start <= _order(c["case_id"])[:3] <= args.stop]
    if not selected:
        raise SystemExit(f"No cases selected between {args.start} and {args.stop}.")

    records = []
    for case in selected:
        stem = Path(case["video_file"]).stem          # V1_video, V7_4seconds, …
        command = client + [
            "--prompt-file", str(ROOT / case["prompt_file"]),
            "--first-frame", str(FRAMES / case["first_frame"]),
            "--duration", str(case["duration_s"]),
            "--stem", stem,
            "--out-dir", str(OUTPUT_DIR),
        ]
        if case.get("last_frame"):
            command += ["--last-frame", str(FRAMES / case["last_frame"])]
        if args.allow_credits:
            command.append("--allow-credits")

        print("Running:", " ".join(command), flush=True)
        completed = subprocess.run(command, cwd=ROOT)
        if completed.returncode != 0:
            print(f"Generation failed for {case['case_id']}; stopping.", file=sys.stderr)
            return completed.returncode
        if not args.allow_credits:
            records.append({"test_id": case["case_id"], "mode": "dry-run (Generate not clicked)",
                            "prompt_file": case["prompt_file"], "first_frame": case["first_frame"],
                            "last_frame": case.get("last_frame"), "duration_s": case["duration_s"]})
            continue

        generated = sorted(OUTPUT_DIR.glob(f"{stem}-*.mp4"), key=lambda p: p.stat().st_mtime_ns)
        if not generated:
            print(f"No downloaded video found for {case['case_id']}; stopping.", file=sys.stderr)
            return 1
        newest = generated[-1]
        canonical = OUTPUT_DIR / case["video_file"]
        shutil.copyfile(newest, canonical)
        print(f"Downloaded video: {newest}", flush=True)
        print(f"Canonical output: {canonical}", flush=True)
        records.append({"test_id": case["case_id"], "mode": "generated",
                        "prompt_file": case["prompt_file"], "first_frame": case["first_frame"],
                        "last_frame": case.get("last_frame"), "duration_s": case["duration_s"],
                        "downloaded_file": str(newest.relative_to(ROOT)),
                        "canonical_file": str(canonical.relative_to(ROOT))})

    manifest_path = OUTPUT_DIR / "generation_manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Processed {len(records)} case(s).", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
