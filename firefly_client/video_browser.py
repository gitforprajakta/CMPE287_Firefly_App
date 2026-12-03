"""Member 3 – Adobe Firefly *Generate Video* automation over CDP.

Attaches to the user's own, already signed-in Google Chrome (same pattern as Member 2's
firefly_client/browser.py).  Login and authentication are always done by the user.

Modes (nothing is generated unless --allow-credits is given):

  --inspect         open Generate Video, screenshot it and dump every visible control
                    (role, name, text) to evidence/firefly_video_ui/.  No input, no credits.
  --dry-run         (default) configure a case end-to-end – model, first/last frame,
                    prompt, duration, resolution, aspect ratio, FPS, audio – screenshot the
                    filled form and STOP before Generate.  No credits.
  --allow-credits   same as dry-run, then click Generate, wait for the MP4, download it,
                    validate it with ffprobe and append to the generation manifest.
                    CONSUMES ADOBE GENERATIVE CREDITS – only with the owner's approval.

Usage
  ./scripts/start_chrome_for_firefly_video.sh          # sign in yourself in that window
  python -m firefly_client.video_browser --inspect
  python -m firefly_client.video_browser --case M3-V01 --dry-run
  python -m firefly_client.video_browser --case M3-V01 --allow-credits

Settings come from prompts/video_continuity/manifest.json (generation_settings + case),
and prompts are read verbatim from the case's prompt file.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

from firefly_client.browser import DEFAULT_CDP, _connect_cdp, _is_signed_in, wait_for_login

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "prompts" / "video_continuity" / "manifest.json"
VIDEO_URL = "https://firefly.adobe.com/generate/video"
UI_DIR = ROOT / "evidence" / "firefly_video_ui"
OUT_DIR = ROOT / "evidence" / "videos" / "member3" / "generated"
GEN_MANIFEST = OUT_DIR / "generation_manifest.json"


class StepError(RuntimeError):
    """A UI step could not be completed; the run stops instead of guessing."""


# ----------------------------------------------------------------------------- page helpers

def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _shot(page: Page, name: str) -> Path:
    UI_DIR.mkdir(parents=True, exist_ok=True)
    path = UI_DIR / f"{_stamp()}_{name}.png"
    page.screenshot(path=str(path), full_page=False)
    print(f"screenshot {path.relative_to(ROOT)}", flush=True)
    return path


def open_video_page(context) -> Page:
    for p in context.pages:
        if "firefly.adobe.com/generate/video" in (p.url or ""):
            p.bring_to_front()
            return p
    page = context.new_page()
    page.goto(VIDEO_URL, wait_until="domcontentloaded", timeout=90000)
    page.wait_for_timeout(4000)
    return page


def dump_controls(page: Page) -> list[dict]:
    """Every visible interactive element with its accessible role/name (for --inspect)."""
    return page.evaluate(
        """() => {
          const sel = 'button,[role=button],[role=combobox],[role=option],[role=tab],[role=switch],[role=slider],'
                    + '[role=menuitem],[role=radio],input,textarea,select,[contenteditable=true],sp-picker,sp-menu-item';
          const out = [];
          for (const el of document.querySelectorAll(sel)) {
            const r = el.getBoundingClientRect();
            if (!r.width || !r.height) continue;
            out.push({tag: el.tagName.toLowerCase(), role: el.getAttribute('role'), type: el.getAttribute('type'),
                      name: el.getAttribute('aria-label') || el.getAttribute('label') || el.getAttribute('placeholder') || '',
                      text: (el.innerText || el.value || '').trim().slice(0, 80),
                      testid: el.getAttribute('data-testid'), x: Math.round(r.x), y: Math.round(r.y)});
          }
          return out;
        }"""
    )


def _visible(loc):
    for i in range(loc.count()):
        el = loc.nth(i)
        try:
            if el.is_visible():
                return el
        except Exception:  # noqa: BLE001
            continue
    return None


def _find(page: Page, pattern: str):
    rx = re.compile(pattern, re.I)
    for loc in (page.get_by_role("button", name=rx), page.get_by_role("combobox", name=rx),
                page.get_by_label(rx), page.get_by_text(rx)):
        el = _visible(loc)
        if el is not None:
            return el
    return None


def choose(page: Page, control: str, option: str, required: bool = True) -> bool:
    """Open a picker whose label matches `control` and pick the entry matching `option`.

    If the option is already shown on the control, nothing is clicked."""
    ctl = _find(page, control)
    if ctl is None:
        if required:
            raise StepError(f"control /{control}/ not found – run --inspect and update the selector")
        print(f"  (optional control /{control}/ not present)", flush=True)
        return False
    try:
        if re.search(option, ctl.inner_text(timeout=2000) or "", re.I):
            print(f"  {control}: already '{option}'", flush=True)
            return True
    except Exception:  # noqa: BLE001
        pass
    ctl.click(timeout=5000)
    page.wait_for_timeout(600)
    rx = re.compile(option, re.I)
    for loc in (page.get_by_role("option", name=rx), page.get_by_role("menuitemradio", name=rx),
                page.get_by_role("menuitem", name=rx), page.locator("sp-menu-item", has_text=rx), page.get_by_text(rx)):
        el = _visible(loc)
        if el is not None:
            el.click(timeout=5000)
            page.wait_for_timeout(600)
            print(f"  {control}: '{option}'", flush=True)
            return True
    page.keyboard.press("Escape")
    raise StepError(f"option /{option}/ not offered by /{control}/")


def upload_frame(page: Page, which: str, path: Path) -> None:
    """Upload the first or last keyframe.  Firefly shows two drop zones (start / end frame)."""
    if not path.is_file():
        raise StepError(f"reference frame missing: {path}")
    label = r"first frame|start frame|upload.*first|add.*first" if which == "first" else \
            r"last frame|end frame|upload.*last|add.*last"
    zone = _find(page, label)
    if zone is not None:
        try:
            with page.expect_file_chooser(timeout=6000) as fc:
                zone.click(timeout=5000)
            fc.value.set_files(str(path))
            page.wait_for_timeout(3000)
            print(f"  uploaded {which} frame {path.name}", flush=True)
            return
        except Exception as exc:  # noqa: BLE001
            print(f"  file chooser via /{label}/ failed ({exc}); trying file inputs", flush=True)
    inputs = page.locator("input[type='file']")
    idx = 0 if which == "first" else 1
    if inputs.count() > idx:
        inputs.nth(idx).set_input_files(str(path))
        page.wait_for_timeout(3000)
        print(f"  uploaded {which} frame {path.name} (input #{idx})", flush=True)
        return
    raise StepError(f"no upload control for the {which} frame")


def fill_prompt(page: Page, prompt: str) -> None:
    box = _visible(page.get_by_role("textbox", name=re.compile("prompt", re.I))) or \
          _visible(page.locator("textarea, [contenteditable='true']"))
    if box is None:
        raise StepError("prompt box not found")
    box.fill(prompt)
    page.wait_for_timeout(500)
    got = box.input_value() if box.evaluate("e => 'value' in e") else box.inner_text()
    if got.strip() != prompt.strip():
        raise StepError(f"prompt not accepted verbatim ({len(got)} of {len(prompt)} chars) – Firefly may truncate")
    print(f"  prompt entered verbatim ({len(prompt)} chars)", flush=True)


def set_audio_off(page: Page) -> None:
    sw = _visible(page.get_by_role("switch", name=re.compile("audio|sound", re.I)))
    if sw is None:
        print("  (no audio switch on this model – nothing to disable)", flush=True)
        return
    if sw.is_checked():
        sw.click()
        print("  audio: disabled", flush=True)
    else:
        print("  audio: already disabled", flush=True)


def configure(page: Page, case: dict, settings: dict, ref_dir: Path, prompt: str) -> dict:
    steps = {}
    print(f"configuring {case['case_id']} …", flush=True)
    choose(page, r"model", re.escape(settings["model"]).replace(r"\ ", r"\s*"))
    steps["model"] = settings["model"]
    upload_frame(page, "first", ref_dir / case["first_frame"])
    steps["first_frame"] = case["first_frame"]
    if case.get("last_frame"):
        upload_frame(page, "last", ref_dir / case["last_frame"])
        steps["last_frame"] = case["last_frame"]
    fill_prompt(page, prompt)
    choose(page, r"duration|length", rf"\b{case['duration_s']}\s*(s|sec|seconds)\b")
    choose(page, r"resolution|quality", r"1080")
    choose(page, r"aspect ratio", r"16\s*[:×x]\s*9|widescreen")
    choose(page, r"frame rate|fps", rf"\b{settings['fps']}\b", required=False)
    set_audio_off(page)
    steps.update(duration_s=case["duration_s"], resolution="1080p", aspect="16:9", fps=settings["fps"], audio="off")
    return steps


# ----------------------------------------------------------------------------- generation

def click_generate(page: Page) -> None:
    btn = _visible(page.get_by_role("button", name=re.compile(r"^Generate", re.I)))
    if btn is None or not btn.is_enabled():
        raise StepError("Generate button missing or disabled (sign-in, credits or missing input?)")
    btn.click()
    print("Generate clicked – waiting for the video (can take several minutes)…", flush=True)


def wait_for_video(page: Page, captured: list, timeout_s: int) -> bytes:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if captured:
            return captured[-1]
        for src in page.eval_on_selector_all("video", "vs => vs.map(v => v.currentSrc || v.src).filter(Boolean)"):
            if src.startswith("http") and "generate/video" not in src:
                r = page.request.get(src)
                if r.ok and r.body()[:12].find(b"ftyp") >= 0:
                    return r.body()
        page.wait_for_timeout(5000)
    raise StepError(f"no MP4 produced within {timeout_s} s")


def _validate_mp4(path: Path, case: dict, settings: dict) -> dict:
    from video_checks.video_oracle import check_metadata, decode_video, ffmpeg_decode_errors, ffprobe
    full, _, _ = decode_video(path)
    return check_metadata(ffprobe(path), ffmpeg_decode_errors(path), len(full),
                          {"width": settings["expected_width"], "height": settings["expected_height"],
                           "fps": settings["fps"], "duration_s": case["duration_s"]})


def run_case(page: Page, case: dict, manifest: dict, allow_credits: bool, timeout_s: int) -> dict:
    settings = manifest["generation_settings"]
    prompt = (ROOT / case["prompt_file"]).read_text(encoding="utf-8").strip()
    page.goto(VIDEO_URL, wait_until="domcontentloaded", timeout=90000)
    page.wait_for_timeout(4000)
    record = {"case_id": case["case_id"], "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "prompt_file": case["prompt_file"], "mode": "generate" if allow_credits else "dry-run"}
    try:
        record["settings"] = configure(page, case, settings, ROOT / manifest["reference_dir"], prompt)
        record["form_screenshot"] = str(_shot(page, f"{case['case_id']}_form").relative_to(ROOT))
        if not allow_credits:
            record["status"] = "CONFIGURED (dry-run, Generate not clicked)"
            return record
        captured: list[bytes] = []
        page.on("response", lambda r: captured.append(r.body()) if "video/mp4" in (r.headers.get("content-type") or "")
                and r.status == 200 else None)
        click_generate(page)
        data = wait_for_video(page, captured, timeout_s)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / f"{case['scenario']}_{case['duration_s']}s_{_stamp()}.mp4"
        out.write_bytes(data)
        record["output"] = str(out.relative_to(ROOT))
        record["result_screenshot"] = str(_shot(page, f"{case['case_id']}_result").relative_to(ROOT))
        record["metadata"] = _validate_mp4(out, case, settings)
        record["status"] = "GENERATED" if record["metadata"]["status"] == "PASS" else "GENERATED (metadata FAIL)"
    except StepError as exc:
        record["status"] = "BLOCKED"
        record["error"] = str(exc)
        record["error_screenshot"] = str(_shot(page, f"{case['case_id']}_error").relative_to(ROOT))
    finally:
        record["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return record


def _append_manifest(records: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(GEN_MANIFEST.read_text()) if GEN_MANIFEST.is_file() else {"runs": []}
    data["runs"].extend(records)
    GEN_MANIFEST.write_text(json.dumps(data, indent=2))
    print(f"manifest {GEN_MANIFEST.relative_to(ROOT)}", flush=True)


# ----------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cdp", default=DEFAULT_CDP)
    ap.add_argument("--case", action="append", help="case id from the manifest (repeatable); default all")
    ap.add_argument("--inspect", action="store_true", help="screenshot + control dump only")
    ap.add_argument("--dry-run", action="store_true", help="configure but never click Generate (default)")
    ap.add_argument("--allow-credits", action="store_true", help="click Generate (consumes Adobe credits)")
    ap.add_argument("--timeout", type=int, default=900, help="seconds to wait for each video")
    args = ap.parse_args(argv)
    if args.allow_credits and args.dry_run:
        ap.error("--dry-run and --allow-credits are mutually exclusive")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    with sync_playwright() as p:
        context, _browser = _connect_cdp(p, args.cdp)
        page = open_video_page(context)
        wait_for_login(page)
        if args.inspect:
            controls = dump_controls(page)
            UI_DIR.mkdir(parents=True, exist_ok=True)
            path = UI_DIR / f"{_stamp()}_controls.json"
            path.write_text(json.dumps({"url": page.url, "signed_in": _is_signed_in(page), "controls": controls}, indent=2))
            _shot(page, "generate_video")
            print(f"{len(controls)} controls -> {path.relative_to(ROOT)}")
            return 0
        cases = [c for c in manifest["cases"] if not args.case or c["case_id"] in args.case]
        cases = [c for c in cases if c["case_id"] != "M3-V07-8s"]  # 8 s baseline is the V6 output
        if args.allow_credits:
            print(f"!!! LIVE GENERATION: {len(cases)} video(s) will consume Adobe generative credits", flush=True)
        records = [run_case(page, c, manifest, args.allow_credits, args.timeout) for c in cases]
        _append_manifest(records)
        for r in records:
            print(f"{r['case_id']}: {r['status']}{' – ' + r['error'] if r.get('error') else ''}")
        return 0 if all(r["status"] != "BLOCKED" for r in records) else 2


if __name__ == "__main__":
    sys.exit(main())
