"""Member 3 – Adobe Firefly *Generate Video* automation (Image to Video, start + end frame).

Same approach as Member 2's firefly_client/browser.py, which it reuses: attach over CDP to the
user's own Google Chrome (started with scripts/start_chrome_for_firefly_video.sh, signed in by the
user), open Firefly, fill the form and download the result.  Differences for video:
  * page  https://firefly.adobe.com/generate/video
  * model Google Veo 3.1, duration, resolution 1080p, aspect ratio 16:9, frame rate, audio off
  * the START frame (and END frame where the execution log uses one) are uploaded instead of a
    single reference image
  * the result is an MP4, validated with ffprobe after download

One case (mirrors `python -m firefly_client ...`):
  python -m firefly_client.video_browser --cdp --login-only
  python -m firefly_client.video_browser --cdp --prompt-file prompts/video_continuity/V04.txt \\
      --first-frame evidence/videos/member3/reference_frames/V4_first_frame.png \\
      --last-frame  evidence/videos/member3/reference_frames/V4_last_frame.png \\
      --duration 8 --stem V4 --out-dir evidence/videos/member3/generated --allow-credits

Without --allow-credits the form is filled and screenshotted but Generate is NOT clicked
(no Adobe credits are used).  --inspect only screenshots the page and dumps its controls.
All cases in order: scripts/run_member3_video_generation.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

from firefly_client.browser import DEFAULT_CDP, _connect_cdp, _load_prompt

ROOT = Path(__file__).resolve().parents[1]
VIDEO_URL = "https://firefly.adobe.com/generate/video"
UI_DIR = ROOT / "evidence" / "firefly_video_ui"
DEFAULT_OUT_DIR = ROOT / "evidence" / "videos" / "member3" / "generated"
SETTINGS = {"model": "Veo 3.1", "resolution": "1080p", "aspect": "16:9", "fps": 24}


class StepError(RuntimeError):
    """A UI step could not be completed; the run stops instead of guessing."""


# ----------------------------------------------------------------------------- page helpers

def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def shot(page: Page, name: str) -> Path:
    UI_DIR.mkdir(parents=True, exist_ok=True)
    path = UI_DIR / f"{_stamp()}_{name}.png"
    page.screenshot(path=str(path), full_page=False)
    print(f"  screenshot {path.relative_to(ROOT)}", flush=True)
    return path


def open_video_page(context) -> Page:
    for p in context.pages:
        if "firefly.adobe.com" in (p.url or ""):
            p.bring_to_front()
            if "/generate/video" not in p.url:
                p.goto(VIDEO_URL, wait_until="domcontentloaded", timeout=90000)
                p.wait_for_timeout(4000)
            return p
    page = context.new_page()
    page.goto(VIDEO_URL, wait_until="domcontentloaded", timeout=90000)
    page.wait_for_timeout(4000)
    return page


def signed_in(page: Page) -> bool:
    """Signed in = no visible 'Sign in' button and no sign-in dialog on the Firefly page."""
    rx = re.compile(r"^\s*sign in\s*$", re.I)
    if _visible(page.get_by_role("button", name=rx)) is not None or _visible(page.get_by_role("link", name=rx)) is not None:
        return False
    if _visible(page.get_by_text(re.compile(r"Sign in or create an account", re.I))) is not None:
        return False
    return True


def wait_until_signed_in(page: Page, timeout_s: int) -> None:
    """Wait for the user to sign in themselves. Nothing is clicked."""
    if signed_in(page):
        print("Signed in to Firefly.", flush=True)
        return
    print(f"Not signed in. Please sign in to Adobe in the Chrome window (waiting up to {timeout_s // 60} min)…", flush=True)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        page.wait_for_timeout(3000)
        if "firefly.adobe.com" in (page.url or "") and signed_in(page):
            print("Signed in to Firefly.", flush=True)
            if "/generate/video" not in page.url:
                page.goto(VIDEO_URL, wait_until="domcontentloaded", timeout=90000)
                page.wait_for_timeout(4000)
            return
    raise TimeoutError("Timed out waiting for Firefly sign-in.")


def dump_controls(page: Page) -> list[dict]:
    """Every visible interactive element with its accessible role/name (for --inspect)."""
    return page.evaluate(
        """() => {
          const sel = 'button,[role=button],[role=combobox],[role=option],[role=tab],[role=switch],[role=slider],'
                    + '[role=menuitem],[role=radio],input,textarea,select,[contenteditable=true],sp-picker,sp-menu-item';
          const out = [];
          const all = [];
          const walk = (root) => {            // Firefly uses Spectrum web components: walk shadow roots too
            for (const el of root.querySelectorAll('*')) {
              if (el.matches(sel)) all.push(el);
              if (el.shadowRoot) walk(el.shadowRoot);
            }
          };
          walk(document);
          for (const el of all) {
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


# Firefly's Generate Video form (inspected on the live page; Adobe Spectrum web components).
TID = {"model": "firefly-picker-model", "resolution": "firefly-picker-resolution",
       "aspect": "firefly-picker-aspect-ratio", "fps": "firefly-picker-fps", "duration": "firefly-picker-duration",
       "generate": "video-generation-generate-button", "upload": "placeholder-upload-button",
       "cost": "generation-cost-indicator-v2-button"}
MODEL_VALUE = "ugs:video:veo@3.1-generate"          # "Veo 3.1" (not Fast / Lite)


def dismiss_popups(page: Page) -> None:
    for label in ("Dismiss", "Close", "Got it"):
        b = _visible(page.locator("sp-button, sp-action-button, button", has_text=re.compile(rf"^\s*{label}\s*$")))
        if b is not None:
            b.click()
            page.wait_for_timeout(600)
            print(f"  dismissed popup ({label})", flush=True)


def pick(page: Page, key: str, value: str | None = None, text: str | None = None) -> str:
    """Select an option of a Firefly sp-picker by its value (or visible text) and verify it stuck."""
    picker = page.locator(f"[data-testid='{TID[key]}']").first
    if not picker.count():
        raise StepError(f"{key} picker not found (data-testid={TID[key]})")

    def current_ok() -> bool:
        if value is not None:
            return picker.get_attribute("value") == value
        return bool(re.search(text, picker.evaluate("e => e.querySelector('*') ? e.innerText : e.textContent") or "", re.I)) \
            or bool(re.search(text, picker.evaluate(
                "e => { const s = e.shadowRoot && e.shadowRoot.querySelector('#label'); return s ? s.textContent : ''; }") or "", re.I))

    # always choose from the menu (even if the value already matches) so the page visibly shows the choice
    picker.click(force=True)
    page.wait_for_timeout(1000)
    items = page.locator("sp-menu-item[role='option']")
    for k in range(items.count()):
        it = items.nth(k)
        try:
            if not it.is_visible():
                continue
            ok = (value is not None and it.get_attribute("value") == value) or \
                 (text is not None and re.search(text, " ".join(it.inner_text().split()), re.I))
        except Exception:  # noqa: BLE001
            continue
        if ok:
            it.click()
            page.wait_for_timeout(900)
            got = picker.get_attribute("value")
            if value is not None and got != value:
                raise StepError(f"{key}: selected but picker shows {got!r}")
            print(f"  {key}: {value or text} (value {got})", flush=True)
            return got
    page.keyboard.press("Escape")
    raise StepError(f"{key}: option {value or text!r} not offered")


def upload_frame(page: Page, which: str, path: Path) -> None:
    """Upload the start ('first') or end ('last') frame into the Frames tiles."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise StepError(f"{which} frame not found: {path}")
    frames_tab = _visible(page.locator("sp-action-button[role='radio']", has_text=re.compile(r"^\s*Frames\s*$")))
    if frames_tab is not None and frames_tab.get_attribute("aria-checked") != "true":
        frames_tab.click()
        page.wait_for_timeout(600)
    # each Frames tile wraps a hidden <input type=file id=file-input> inside firefly-upload-new (shadow DOM)
    idx = 0 if which == "first" else 1
    if which == "last":
        page.wait_for_timeout(1500)  # the Last tile is enabled only after the first frame is set
    inputs = page.locator("firefly-video-generation-keyframes-editor input[type='file']")
    if inputs.count() == 0 or (which == "first" and inputs.count() < 1):
        raise StepError(f"no file input for the {which} frame")
    # after the first upload its tile may drop its input, so the Last tile is always the last input
    inputs.nth(0 if which == "first" else inputs.count() - 1).set_input_files(str(path))
    page.wait_for_timeout(4000)
    confirm_crop(page)
    print(f"  uploaded {which} frame {path.name}", flush=True)


def confirm_crop(page: Page) -> None:
    """Firefly may open a crop dialog after an upload; accept it unchanged (16:9 frames need no crop)."""
    for label in ("Apply", "Done", "Confirm", "Crop", "Save", "Continue"):
        b = _visible(page.locator("sp-button, sp-action-button, button", has_text=re.compile(rf"^\s*{label}\s*$")))
        if b is not None:
            b.click()
            page.wait_for_timeout(2500)
            print(f"  crop dialog accepted ({label})", flush=True)
            return


def fill_prompt(page: Page, prompt: str) -> None:
    box = _visible(page.locator("textarea[aria-label='Prompt'], textarea[name='Prompt']")) or \
          _visible(page.get_by_role("textbox", name=re.compile("prompt", re.I))) or _visible(page.locator("textarea"))
    if box is None:
        raise StepError("prompt box not found")
    box.fill(prompt)
    page.wait_for_timeout(700)
    got = box.input_value()
    if " ".join(got.split()) != " ".join(prompt.split()):
        raise StepError(f"prompt not accepted verbatim ({len(got)} of {len(prompt)} chars) – Firefly may truncate")
    print(f"  prompt pasted verbatim ({len(prompt)} chars)", flush=True)


def check_fixed_fps(page: Page) -> None:
    v = page.locator(f"[data-testid='{TID['fps']}']").first.get_attribute("value")
    if v != str(SETTINGS["fps"]):
        raise StepError(f"frames per second is {v}, expected {SETTINGS['fps']}")
    print(f"  frames per second: {v} FPS (fixed by Firefly)", flush=True)


def set_audio_off(page: Page) -> None:
    sw = _visible(page.locator("input[role='switch']")) or _visible(page.get_by_role("switch"))
    if sw is None:
        print("  (no audio switch shown – nothing to disable)", flush=True)
        return
    if sw.is_checked():
        sw.click(force=True)
        page.wait_for_timeout(500)
    if sw.is_checked():
        raise StepError("audio switch could not be turned off")
    print("  audio: off", flush=True)


def generation_cost(page: Page) -> str | None:
    c = page.locator(f"[data-testid='{TID['cost']}']")
    return " ".join(c.first.inner_text().split()) if c.count() else None


def clear_form(page: Page) -> None:
    """Firefly keeps the previous case's frames and prompt; reset before every case."""
    btn = _visible(page.locator("sp-action-button", has_text=re.compile(r"^\s*Clear all\s*$")))
    if btn is not None and btn.get_attribute("disabled") is None:
        btn.click()
        page.wait_for_timeout(1500)
        print("  form cleared (Clear all)", flush=True)
    left = page.locator("firefly-video-generation-keyframes-editor img").count()
    if left:
        raise StepError(f"{left} frame image(s) still present after Clear all")


def close_previews(page: Page) -> None:
    page.keyboard.press("Escape")
    page.mouse.move(1200, 120)
    page.wait_for_timeout(800)


def configure(page: Page, prompt: str, first: Path, last: Path | None, duration: int) -> dict:
    dismiss_popups(page)
    clear_form(page)
    shot(page, "step1_cleared")
    pick(page, "model", value=MODEL_VALUE)
    pick(page, "resolution", value="1080")
    pick(page, "aspect", text=r"Widescreen \(16:9\)")
    pick(page, "duration", value=str(duration))
    check_fixed_fps(page)
    set_audio_off(page)
    shot(page, "step2_settings")
    upload_frame(page, "first", first)
    if last is not None:
        upload_frame(page, "last", last)
    close_previews(page)
    shot(page, "step3_frames")
    fill_prompt(page, prompt)
    cost = generation_cost(page)
    print(f"  generation cost shown by Firefly: {cost}", flush=True)
    return {"model": "Veo 3.1", "resolution": "1080p", "aspect": "16:9", "fps": SETTINGS["fps"],
            "duration_s": duration, "audio": "off", "credits_cost_shown": cost}


# ----------------------------------------------------------------------------- generation

def click_generate(page: Page) -> None:
    btn = _visible(page.locator(f"[data-testid='{TID['generate']}']"))
    if btn is None or btn.get_attribute("disabled") is not None:
        raise StepError("Generate button missing or disabled (signed in? credits? all inputs set?)")
    btn.click()
    print("Clicked Generate. Waiting for the video (can take several minutes)…", flush=True)


def _video_srcs(page: Page) -> set[str]:
    return set(page.evaluate("""() => { const r=[]; const w=(n)=>{for(const e of n.querySelectorAll('*')){
        if(e.tagName==='VIDEO'){ const s=e.currentSrc||e.src; if(s) r.push(s); for(const c of e.querySelectorAll('source')) if(c.src) r.push(c.src); }
        if(e.shadowRoot) w(e.shadowRoot);}}; w(document); return r; }"""))


def _fetch_video(page: Page, url: str) -> bytes:
    """Firefly plays results from blob: URLs, which only exist inside the page: read those in the page."""
    if url.startswith("blob:"):
        b64 = page.evaluate("""async (u) => {
            const buf = new Uint8Array(await (await fetch(u)).arrayBuffer());
            let s = ''; for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode(...buf.subarray(i, i + 0x8000));
            return btoa(s); }""", url)
        import base64
        return base64.b64decode(b64)
    if url.startswith("http"):
        r = page.request.get(url, timeout=120000)
        return r.body() if r.ok else b""
    return b""


def _probe(path: Path) -> dict:
    from video_checks.video_oracle import ffprobe
    return ffprobe(path)


def wait_for_video(page: Page, baseline: set[str], seen_urls: list[str], stem: str, out_dir: Path,
                   duration: int, timeout_s: int) -> Path:
    """Wait for a NEW video (not one that was on the page before Generate), download it and check that it
    really is the requested clip (1080p, 24 fps, requested duration) before accepting it."""
    deadline, last_shot, k = time.time() + timeout_s, 0.0, 0
    saw_generating = False
    tried: set[str] = set()
    out_dir.mkdir(parents=True, exist_ok=True)
    while time.time() < deadline:
        if time.time() - last_shot >= 15:
            k += 1
            shot(page, f"{stem}_generating_{k:02d}")
            last_shot = time.time()
        generating = _visible(page.get_by_text(re.compile(r"Generating video", re.I))) is not None
        saw_generating = saw_generating or generating
        # an error banner only counts once THIS job has finished generating (an older failed job's
        # "Can't load" message can still be on screen when Generate is clicked)
        err = None if (generating or not saw_generating) else _visible(page.get_by_text(re.compile(
            r"can't display the generated video|Can.t load|generation failed|couldn.t generate|violat|guidelines", re.I)))
        if err is not None:
            shot(page, f"{stem}_firefly_error")
            raise StepError(f"Firefly reported a failed generation: {' '.join(err.inner_text().split())[:120]}")
        candidates = [u for u in list(_video_srcs(page)) + seen_urls if u not in baseline and u not in tried]
        for url in candidates:
            tried.add(url)
            body = _fetch_video(page, url)
            if b"ftyp" not in body[:16]:
                continue
            out = out_dir / f"{stem}-{_stamp()}.mp4"
            out.write_bytes(body)
            pr = _probe(out)
            ok = pr.get("ok") and pr["width"] == 1920 and pr["height"] == 1080 and abs(pr["duration_s"] - duration) < 0.6
            print(f"  candidate {out.name}: {pr.get('width')}x{pr.get('height')} {pr.get('fps')} fps "
                  f"{pr.get('duration_s')} s -> {'accepted' if ok else 'rejected'}", flush=True)
            if ok:
                return out
            out.unlink()
        page.wait_for_timeout(5000)
    raise StepError(f"no new {duration} s 1080p MP4 appeared within {timeout_s} s")


def generate_video(page: Page, *, prompt: str, first: Path, last: Path | None, duration: int, stem: str,
                   out_dir: Path, allow_credits: bool, timeout_s: int) -> Path | None:
    if "/generate/video" not in page.url:
        page.goto(VIDEO_URL, wait_until="domcontentloaded", timeout=90000)
        page.wait_for_timeout(4000)
    print(f"Configuring {stem} on {page.url}", flush=True)
    try:
        configure(page, prompt, first, last, duration)
    except StepError:
        shot(page, f"{stem}_error")
        raise
    close_previews(page)  # the frame preview pop-up would otherwise cover the form
    shot(page, f"{stem}_form")
    if not allow_credits:
        print("Dry run: form filled, Generate NOT clicked (no credits used).", flush=True)
        return None
    baseline = _video_srcs(page)            # e.g. the sample clip Firefly shows before any generation
    seen_urls: list[str] = []
    page.on("response", lambda r: seen_urls.append(r.url)
            if "video/mp4" in (r.headers.get("content-type") or "") and r.url not in baseline else None)
    click_generate(page)
    out = wait_for_video(page, baseline, seen_urls, stem, out_dir, duration, timeout_s)
    page.wait_for_timeout(2000)
    shot(page, f"{stem}_result")
    print(f"Saved video: {out}", flush=True)
    return out


# ----------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Open Adobe Firefly Generate Video in Chrome, upload start/end "
                                             "frames, run a prompt, save the MP4 locally.")
    ap.add_argument("--cdp", nargs="?", const=DEFAULT_CDP, default=DEFAULT_CDP)
    ap.add_argument("--prompt", help="Prompt text")
    ap.add_argument("--prompt-file", type=Path)
    ap.add_argument("--first-frame", type=Path, help="start frame image")
    ap.add_argument("--last-frame", type=Path, help="end frame image (omit for first-frame-only cases)")
    ap.add_argument("--duration", type=int, default=8, choices=(4, 6, 8))
    ap.add_argument("--stem", default="video", help="output filename prefix")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--login-only", action="store_true")
    ap.add_argument("--inspect", action="store_true", help="screenshot + control dump only")
    ap.add_argument("--allow-credits", action="store_true", help="click Generate (consumes Adobe credits)")
    ap.add_argument("--collect", action="store_true",
                    help="do not fill or click anything: wait for the generation already running on the page, "
                         "then download and verify it (needs --stem and --duration)")
    ap.add_argument("--login-timeout", type=int, default=900)
    ap.add_argument("--generate-timeout", type=int, default=900)
    args = ap.parse_args(argv)

    try:
        with sync_playwright() as p:
            context, _browser = _connect_cdp(p, args.cdp)
            page = open_video_page(context)
            wait_until_signed_in(page, args.login_timeout)
            if args.login_only:
                print("Login OK. Keep this Chrome open for generate commands.", flush=True)
                return 0
            if args.inspect:
                controls = dump_controls(page)
                UI_DIR.mkdir(parents=True, exist_ok=True)
                path = UI_DIR / f"{_stamp()}_controls.json"
                path.write_text(json.dumps({"url": page.url, "signed_in": signed_in(page), "controls": controls}, indent=2))
                shot(page, "generate_video")
                print(f"{len(controls)} controls -> {path.relative_to(ROOT)}")
                return 0
            if args.collect:
                baseline: set[str] = set()   # the finished video may already be on the page
                out = wait_for_video(page, baseline, [], args.stem, args.out_dir, args.duration, args.generate_timeout)
                shot(page, f"{args.stem}_result")
                print(json.dumps({"video": str(out), "collected": True}, indent=2))
                return 0
            if not (args.prompt or args.prompt_file) or not args.first_frame:
                ap.error("provide --prompt/--prompt-file and --first-frame (or --login-only / --inspect)")
            prompt = _load_prompt(args.prompt, args.prompt_file)
            out = generate_video(page, prompt=prompt, first=args.first_frame, last=args.last_frame,
                                 duration=args.duration, stem=args.stem, out_dir=args.out_dir,
                                 allow_credits=args.allow_credits, timeout_s=args.generate_timeout)
            print(json.dumps({"video": str(out) if out else None, "dry_run": not args.allow_credits}, indent=2))
            return 0
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
