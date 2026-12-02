"""Run the seven Member 2 prompts through the existing Firefly browser client.

Login remains manual. Start Chrome with remote debugging, sign in normally,
then run this script. It reuses the existing browser session for each prompt.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = ROOT / "prompts" / "classroom_storyboard"
OUTPUT_DIR = ROOT / "evidence" / "images" / "classroom"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cdp", default="http://127.0.0.1:9222")
    parser.add_argument("--start", default="E01")
    parser.add_argument("--stop", default="E07")
    parser.add_argument("--login-only", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.login_only:
        command = [sys.executable, "-m", "firefly_client", "--cdp", args.cdp, "--login-only"]
        return subprocess.run(command, cwd=ROOT).returncode

    cases = sorted(PROMPT_DIR.glob("E[0-9][0-9].txt"))
    selected = [p for p in cases if args.start <= p.stem <= args.stop]
    if not selected:
        raise SystemExit(f"No prompt files selected between {args.start} and {args.stop}.")

    manifest = []
    for prompt_file in selected:
        stem = prompt_file.stem
        command = [
            sys.executable, "-m", "firefly_client",
            "--cdp", args.cdp,
            "--prompt-file", str(prompt_file),
            "--stem", stem,
            "--out-dir", str(OUTPUT_DIR),
        ]
        print("Running:", " ".join(command), flush=True)
        completed = subprocess.run(command, cwd=ROOT)
        if completed.returncode != 0:
            print(f"Generation failed for {stem}; stopping.", file=sys.stderr)
            return completed.returncode
        generated = sorted(
            [path for path in OUTPUT_DIR.glob(f"{stem}-*") if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}],
            key=lambda path: path.stat().st_mtime,
        )
        if not generated:
            print(f"No downloaded image found for {stem}; stopping.", file=sys.stderr)
            return 1
        canonical = OUTPUT_DIR / f"{stem}.png"
        shutil.copyfile(generated[-1], canonical)
        print(f"Canonical output: {canonical}", flush=True)
        manifest.append({"test_id": stem, "prompt_file": str(prompt_file.relative_to(ROOT))})

    (OUTPUT_DIR / "generation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(manifest)} case(s) under {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
