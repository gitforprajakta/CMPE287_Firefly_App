"""Generate images by driving the Adobe Firefly website in Chrome.

Adobe login often fails inside Playwright's bundled Chromium. Preferred path:

  1) ./scripts/start_chrome_for_firefly.sh
  2) Sign in normally in that Chrome window
  3) python -m firefly_client --cdp http://127.0.0.1:9222 --prompt-file ...

Or try: python -m firefly_client --chrome --login-only
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import Browser, BrowserContext, Download, Page
from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / ".firefly_profile"
DEFAULT_OUT_DIR = ROOT / "evidence" / "images" / "generated"
FIREFLY_URL = "https://firefly.adobe.com/generate/image"
DEFAULT_CDP = "http://127.0.0.1:9222"

IMAGE_URL_RE = re.compile(
    r"(firefly|adobe|clio|blob\.core|akamai|ff-cdn|generative).*\.(?:jpg|jpeg|png|webp)",
    re.I,
)


def _load_prompt(prompt: str | None, prompt_file: Path | None) -> str:
    if prompt_file is not None:
        path = prompt_file if prompt_file.is_file() else ROOT / prompt_file
        text = path.read_text().strip()
    else:
        text = (prompt or "").strip()
    if not text:
        raise SystemExit("Prompt is empty.")
    return text


def _launch_context(p, *, headed: bool = True, use_chrome: bool = True):
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    # Prefer real Google Chrome — Adobe SSO / Google login works much better there.
    channels: list[str | None] = ["chrome", None] if use_chrome else [None, "chrome"]
    last_error: Exception | None = None
    for channel in channels:
        try:
            kwargs = {
                "user_data_dir": str(PROFILE_DIR),
                "headless": not headed,
                "args": [
                    "--disable-blink-features=AutomationControlled",
                    "--disable-popup-blocking",
                ],
                "viewport": {"width": 1400, "height": 900},
                "ignore_default_args": ["--enable-automation"],
            }
            if channel:
                kwargs["channel"] = channel
            print(
                f"Launching {'Google Chrome' if channel else 'Playwright Chromium'}…",
                flush=True,
            )
            context = p.chromium.launch_persistent_context(**kwargs)
            print(
                f"Browser ready: {'Google Chrome' if channel else 'Playwright Chromium'}",
                flush=True,
            )
            return context, None
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"Could not launch channel={channel!r}: {exc}", flush=True)
    raise RuntimeError(f"Could not launch Chrome or Chromium via Playwright: {last_error}")


def _connect_cdp(p, cdp_url: str) -> tuple[BrowserContext, Browser]:
    print(f"Attaching to Chrome via CDP: {cdp_url}", flush=True)
    browser = p.chromium.connect_over_cdp(cdp_url)
    if not browser.contexts:
        raise RuntimeError(
            f"Connected to {cdp_url} but found no browser contexts. "
            "Is Chrome running with --remote-debugging-port?"
        )
    context = browser.contexts[0]
    print("Attached to your open Chrome window.", flush=True)
    return context, browser


def _open_firefly_page(context: BrowserContext) -> Page:
    for existing in context.pages:
        if "firefly.adobe.com" in (existing.url or ""):
            existing.bring_to_front()
            return existing
    page = context.new_page()
    page.goto(FIREFLY_URL, wait_until="domcontentloaded", timeout=90000)
    return page


def _is_signed_in(page: Page) -> bool:
    for pattern in (r"^Sign in$", r"^Log in$", r"^Sign In$"):
        sign_in = page.get_by_role("button", name=re.compile(pattern, re.I))
        try:
            if sign_in.count() and sign_in.first.is_visible():
                return False
        except Exception:  # noqa: BLE001
            continue
    link = page.get_by_role("link", name=re.compile(r"^Sign in$", re.I))
    try:
        if link.count() and link.first.is_visible():
            return False
    except Exception:  # noqa: BLE001
        pass
    prompt = page.get_by_role("textbox", name=re.compile(r"Prompt", re.I))
    try:
        if prompt.count() and prompt.first.is_visible():
            # Guest mode can still show a prompt box; treat visible Sign in as decisive above.
            return True
    except Exception:  # noqa: BLE001
        pass
    # Adobe account avatar / profile often appears when signed in.
    for name in (r"Account", r"Profile", r"Your account"):
        el = page.get_by_role("button", name=re.compile(name, re.I))
        try:
            if el.count() and el.first.is_visible():
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _click_sign_in(page: Page) -> None:
    candidates = [
        page.get_by_role("button", name=re.compile(r"^Sign in$", re.I)),
        page.get_by_role("link", name=re.compile(r"^Sign in$", re.I)),
        page.get_by_text(re.compile(r"^Sign in$", re.I)),
    ]
    for loc in candidates:
        try:
            if loc.count() and loc.first.is_visible():
                print("Clicking Sign in…", flush=True)
                with page.context.expect_page(timeout=8000) as popup_info:
                    loc.first.click(timeout=5000)
                try:
                    popup = popup_info.value
                    popup.wait_for_load_state("domcontentloaded", timeout=30000)
                    print(f"Login window opened: {popup.url}", flush=True)
                except Exception:  # noqa: BLE001
                    # Sometimes Sign in navigates the same tab instead of a popup.
                    pass
                return
        except PlaywrightTimeout:
            # No popup — same-tab navigation is fine.
            return
        except Exception:  # noqa: BLE001
            continue


def wait_for_login(page: Page, timeout_sec: int = 900) -> None:
    page.wait_for_timeout(1500)
    if _is_signed_in(page):
        print("Already signed in.", flush=True)
        return

    _click_sign_in(page)

    print("", flush=True)
    print("=" * 64, flush=True)
    print("LOGIN HELP (Adobe often blocks automation Chromium)", flush=True)
    print("1. Prefer the dedicated Chrome helper:", flush=True)
    print("     ./scripts/start_chrome_for_firefly.sh", flush=True)
    print("   Sign in there like a normal browser, then use --cdp.", flush=True)
    print("2. If a login popup opened, complete email/password/MFA there.", flush=True)
    print("3. Do NOT close the main Firefly window until this script finishes.", flush=True)
    print(f"Waiting up to {timeout_sec // 60} minutes for a signed-in Generate page…", flush=True)
    print("=" * 64, flush=True)

    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            # Prefer any Firefly tab that is already signed in.
            for candidate in page.context.pages:
                url = candidate.url or ""
                if "firefly.adobe.com" not in url and "adobe.com" not in url:
                    continue
                if _is_signed_in(candidate):
                    candidate.bring_to_front()
                    print(f"Sign-in detected on {candidate.url}", flush=True)
                    return
            if page.is_closed():
                raise RuntimeError(
                    "The browser window was closed before sign-in finished.\n"
                    "Use the reliable path:\n"
                    "  ./scripts/start_chrome_for_firefly.sh\n"
                    "  # sign in inside that Chrome\n"
                    "  python -m firefly_client --cdp http://127.0.0.1:9222 --login-only"
                )
            page.wait_for_timeout(2000)
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            if "has been closed" in msg or "target closed" in msg:
                raise RuntimeError(
                    "Browser closed during login. Use ./scripts/start_chrome_for_firefly.sh "
                    "then: python -m firefly_client --cdp http://127.0.0.1:9222 --login-only"
                ) from exc
            time.sleep(1.5)
    raise TimeoutError(
        "Timed out waiting for Adobe Firefly sign-in.\n"
        "Most reliable fix:\n"
        "  1) ./scripts/start_chrome_for_firefly.sh\n"
        "  2) Sign in in that normal Chrome window\n"
        "  3) python -m firefly_client --cdp http://127.0.0.1:9222 --prompt-file prompts/childhood_happy.txt --stem LS-AGE-05"
    )


def _set_aspect_ratio_16_9(page: Page) -> None:
    try:
        page.get_by_role("button", name=re.compile(r"Aspect ratio", re.I)).first.click(
            timeout=5000
        )
        for label in ("Widescreen", "16:9", "16 × 9", "16x9"):
            option = page.get_by_role("option", name=re.compile(label, re.I))
            if option.count() == 0:
                option = page.get_by_text(re.compile(label, re.I))
            if option.count():
                option.first.click(timeout=3000)
                print(f"Aspect ratio set via '{label}'.", flush=True)
                return
        page.keyboard.press("Escape")
    except Exception as exc:  # noqa: BLE001
        print(f"Could not set aspect ratio (continuing): {exc}", flush=True)


def _fill_prompt(page: Page, prompt: str) -> None:
    box = page.get_by_role("textbox", name=re.compile(r"Prompt", re.I))
    if box.count() == 0:
        box = page.locator("textarea, [role='textbox'], [contenteditable='true']")
    target = box.first
    target.fill(prompt)
    page.wait_for_timeout(500)
    print(f"Prompt pasted ({len(prompt)} chars).", flush=True)


def _upload_reference(page: Page, reference_path: Path | None) -> None:
    """Upload a Firefly reference image when one was supplied."""
    if reference_path is None:
        return
    reference_path = reference_path.expanduser().resolve()
    if not reference_path.is_file():
        raise FileNotFoundError(f"Reference image not found: {reference_path}")

    file_input = page.locator("input[type='file']")
    if file_input.count():
        file_input.first.set_input_files(str(reference_path))
        page.wait_for_timeout(2000)
        print(f"Uploaded reference image: {reference_path}", flush=True)
        return

    labels = re.compile(
        r"reference images|upload|add image|image reference|structure",
        re.I,
    )
    candidates = [
        page.get_by_role("button", name=labels),
        page.get_by_text(labels),
    ]
    for candidate in candidates:
        for index in range(min(candidate.count(), 12)):
            control = candidate.nth(index)
            try:
                if not control.is_visible():
                    continue
                with page.expect_file_chooser(timeout=5000) as chooser_info:
                    control.click(timeout=5000)
                chooser_info.value.set_files(str(reference_path))
                page.wait_for_timeout(2000)
                print(f"Uploaded reference image: {reference_path}", flush=True)
                return
            except Exception:
                continue

    raise RuntimeError(
        "Could not find Firefly's reference-image upload control."
    )


def _click_generate(page: Page) -> None:
    buttons = page.get_by_role("button", name=re.compile(r"^Generate$", re.I))
    clicked = False
    count = buttons.count()
    for i in range(count - 1, -1, -1):
        btn = buttons.nth(i)
        try:
            if btn.is_enabled() and btn.is_visible():
                btn.click(timeout=5000)
                clicked = True
                break
        except Exception:  # noqa: BLE001
            continue
    if not clicked:
        raise RuntimeError("Could not find an enabled Generate button. Are you signed in?")
    print("Clicked Generate. Waiting for images…", flush=True)


def _collect_network_images(page: Page, bag: list[tuple[str, bytes]]) -> None:
    def on_response(response) -> None:
        try:
            url = response.url
            if response.status != 200:
                return
            ctype = (response.headers.get("content-type") or "").lower()
            if not (
                "image/" in ctype
                or IMAGE_URL_RE.search(url)
                or url.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
            ):
                return
            body = response.body()
            if len(body) < 40_000:
                return
            bag.append((url, body))
        except Exception:  # noqa: BLE001
            return

    page.on("response", on_response)


def _wait_for_results(
    page: Page,
    *,
    timeout_sec: int = 300,
    min_wait_sec: int = 12,
    network_before: int = 0,
    bag: list[tuple[str, bytes]] | None = None,
) -> None:
    """Wait for a *new* generation.

    Firefly often still shows Download from the previous run, so we:
    - always wait at least min_wait_sec after Generate
    - prefer fresh large network image payloads captured after the click
    """
    started = time.time()
    deadline = started + timeout_sec
    while time.time() < deadline:
        elapsed = time.time() - started
        if bag is not None and elapsed >= min_wait_sec:
            fresh = bag[network_before:]
            big = [item for item in fresh if len(item[1]) >= 200_000]
            if big:
                print(
                    f"New generation detected via network "
                    f"({len(big)} large image response(s) after Generate).",
                    flush=True,
                )
                return
        if elapsed >= min_wait_sec + 8:
            # Secondary signal: page shows generating finished / new tiles.
            download_btn = page.get_by_role(
                "button", name=re.compile(r"Download|Save|Export", re.I)
            )
            if download_btn.count():
                try:
                    if download_btn.first.is_visible():
                        print(
                            "Result UI still present after wait; proceeding to capture.",
                            flush=True,
                        )
                        return
                except Exception:  # noqa: BLE001
                    pass
        page.wait_for_timeout(2000)
    raise TimeoutError(
        f"Timed out after {timeout_sec}s waiting for Firefly to finish generating."
    )


def _try_ui_downloads(page: Page, out_dir: Path, stem: str) -> list[Path]:
    saved: list[Path] = []
    buttons = page.get_by_role("button", name=re.compile(r"Download|Save|Export", re.I))
    n = min(buttons.count(), 4)
    for i in range(n):
        btn = buttons.nth(i)
        for attempt in range(1, 4):
            try:
                if not btn.is_visible() or not btn.is_enabled():
                    break
                with page.expect_download(timeout=30000) as download_info:
                    btn.click(timeout=10000)
                download: Download = download_info.value
                failure = download.failure()
                if failure:
                    raise RuntimeError(failure)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                suffix = Path(download.suggested_filename).suffix or ".jpg"
                dest = out_dir / f"{stem}-{stamp}-{i + 1}{suffix}"
                download.save_as(str(dest))
                if dest.is_file() and dest.stat().st_size > 40_000:
                    saved.append(dest)
                    print(f"Downloaded via UI: {dest}", flush=True)
                    break
                raise RuntimeError("Downloaded file is missing or too small")
            except PlaywrightTimeout:
                print(
                    f"UI download {i + 1} timed out (attempt {attempt}/3).",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"UI download {i + 1} failed (attempt {attempt}/3): {exc}",
                    flush=True,
                )
            if attempt < 3:
                page.wait_for_timeout(2000)
    return saved


def _save_network_images(
    bag: list[tuple[str, bytes]], out_dir: Path, stem: str, limit: int = 2
) -> list[Path]:
    unique: dict[str, bytes] = {}
    for url, body in bag:
        unique[url] = body
    ranked = sorted(unique.items(), key=lambda item: len(item[1]), reverse=True)
    saved: list[Path] = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for index, (url, body) in enumerate(ranked[:limit], start=1):
        ext = ".png" if body[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
        dest = out_dir / f"{stem}-{stamp}-net{index}{ext}"
        dest.write_bytes(body)
        saved.append(dest)
        print(f"Saved from network ({len(body)} bytes): {dest}", flush=True)
        print(f"  source: {url[:120]}", flush=True)
    return saved


def _run_with_context(
    context: BrowserContext,
    *,
    prompt: str | None,
    stem: str,
    out_dir: Path,
    login_timeout_sec: int,
    generate_timeout_sec: int,
    login_only: bool,
    close_context: bool,
    reference_path: Path | None = None,
) -> list[Path]:
    page = _open_firefly_page(context)
    print(f"Using page: {page.url}", flush=True)
    if "generate/image" not in (page.url or ""):
        page.goto(FIREFLY_URL, wait_until="domcontentloaded", timeout=90000)
        page.wait_for_timeout(2000)
    wait_for_login(page, timeout_sec=login_timeout_sec)
    if login_only:
        print("Login OK. You can keep this Chrome open for generate commands.", flush=True)
        if close_context:
            context.close()
        return []

    assert prompt is not None
    captured: list[tuple[str, bytes]] = []
    _collect_network_images(page, captured)
    if "/generate/image" not in page.url:
        page.goto(FIREFLY_URL, wait_until="domcontentloaded", timeout=90000)
        page.wait_for_timeout(2000)
    _set_aspect_ratio_16_9(page)
    _upload_reference(page, reference_path)
    _fill_prompt(page, prompt)
    before = len(captured)
    _click_generate(page)
    _wait_for_results(
        page,
        timeout_sec=generate_timeout_sec,
        min_wait_sec=12,
        network_before=before,
        bag=captured,
    )
    page.wait_for_timeout(2000)
    # Prefer network captures from *after* Generate — avoids saving the previous image.
    fresh = captured[before:]
    saved = _save_network_images(fresh, out_dir, stem, limit=2)
    if not saved:
        print("No fresh network images; trying UI Download…", flush=True)
        saved = _try_ui_downloads(page, out_dir, stem)
    if not saved:
        raise RuntimeError(
            "Firefly generated a result, but no valid image download was captured. "
            "Retry the case or use the Firefly Download button manually."
        )
    if close_context:
        context.close()
    return saved


def generate_via_browser(
    prompt: str,
    *,
    stem: str = "firefly",
    out_dir: Path | None = None,
    headed: bool = True,
    use_chrome: bool = True,
    cdp_url: str | None = None,
    login_timeout_sec: int = 900,
    generate_timeout_sec: int = 300,
    reference_path: Path | None = None,
) -> list[Path]:
    dest = out_dir or DEFAULT_OUT_DIR
    dest.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        if cdp_url:
            context, browser = _connect_cdp(p, cdp_url)
            return _run_with_context(
                context,
                prompt=prompt,
                stem=stem,
                out_dir=dest,
                login_timeout_sec=login_timeout_sec,
                generate_timeout_sec=generate_timeout_sec,
                login_only=False,
                close_context=False,
                reference_path=reference_path,
            )
        context, _ = _launch_context(p, headed=headed, use_chrome=use_chrome)
        return _run_with_context(
            context,
            prompt=prompt,
            stem=stem,
            out_dir=dest,
            login_timeout_sec=login_timeout_sec,
            generate_timeout_sec=generate_timeout_sec,
            login_only=False,
            close_context=True,
            reference_path=reference_path,
        )


def login_only(
    *,
    headed: bool = True,
    use_chrome: bool = True,
    cdp_url: str | None = None,
    timeout_sec: int = 900,
) -> None:
    with sync_playwright() as p:
        if cdp_url:
            context, browser = _connect_cdp(p, cdp_url)
            _run_with_context(
                context,
                prompt=None,
                stem="login",
                out_dir=DEFAULT_OUT_DIR,
                login_timeout_sec=timeout_sec,
                generate_timeout_sec=60,
                login_only=True,
                close_context=False,
            )
            print("CDP session verified. Chrome can stay open.", flush=True)
            return
        context, _ = _launch_context(p, headed=headed, use_chrome=use_chrome)
        _run_with_context(
            context,
            prompt=None,
            stem="login",
            out_dir=DEFAULT_OUT_DIR,
            login_timeout_sec=timeout_sec,
            generate_timeout_sec=60,
            login_only=True,
            close_context=True,
        )
        print(f"Session saved in {PROFILE_DIR}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Open Adobe Firefly in Chrome, run a prompt, save the image locally."
    )
    parser.add_argument("--prompt", help="Prompt text")
    parser.add_argument("--prompt-file", type=Path, help="Path to prompt text file")
    parser.add_argument("--stem", default="firefly", help="Output filename prefix")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--reference-image", type=Path, default=None)
    parser.add_argument("--login-only", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--chrome",
        action="store_true",
        default=True,
        help="Use installed Google Chrome (default)",
    )
    parser.add_argument(
        "--chromium",
        action="store_true",
        help="Force Playwright Chromium instead of Google Chrome",
    )
    parser.add_argument(
        "--cdp",
        nargs="?",
        const=DEFAULT_CDP,
        default=None,
        help=(
            "Attach to Chrome started with remote debugging "
            f"(default URL {DEFAULT_CDP}). Recommended for Adobe login."
        ),
    )
    parser.add_argument("--login-timeout", type=int, default=900)
    parser.add_argument("--generate-timeout", type=int, default=300)
    args = parser.parse_args(argv)
    use_chrome = not args.chromium

    try:
        if args.login_only:
            login_only(
                headed=not args.headless,
                use_chrome=use_chrome,
                cdp_url=args.cdp,
                timeout_sec=args.login_timeout,
            )
            return 0
        if not args.prompt and not args.prompt_file:
            parser.error("Provide --prompt, --prompt-file, or --login-only")
        prompt = _load_prompt(args.prompt, args.prompt_file)
        paths = generate_via_browser(
            prompt,
            stem=args.stem,
            out_dir=args.out_dir,
            headed=not args.headless,
            use_chrome=use_chrome,
            cdp_url=args.cdp,
            login_timeout_sec=args.login_timeout,
            generate_timeout_sec=args.generate_timeout,
            reference_path=args.reference_image,
        )
        print(json.dumps({"images": [str(p) for p in paths]}, indent=2))
        return 0 if paths else 1
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
