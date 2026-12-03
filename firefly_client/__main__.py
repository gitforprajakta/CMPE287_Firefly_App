"""CLI entry for Firefly generation.

Default: browser automation (no API keys).

Examples:
  python -m firefly_client --login-only
  python -m firefly_client --prompt-file prompts/childhood_happy.txt --stem LS-AGE-05
  python -m firefly_client --api --prompt "a red bicycle"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from firefly_client.api import ROOT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate an image with Adobe Firefly "
        "(browser by default, or API)."
    )

    parser.add_argument(
        "--api",
        action="store_true",
        help="Use Firefly Services API "
        "(needs Developer Console Client ID/Secret)",
    )

    parser.add_argument(
        "--browser",
        action="store_true",
        help="Drive firefly.adobe.com in Chrome "
        "(default if --api is not set)",
    )

    group = parser.add_mutually_exclusive_group(required=False)

    group.add_argument(
        "--prompt",
        help="Prompt text",
    )

    group.add_argument(
        "--prompt-file",
        type=Path,
        help="Path to a text file with the prompt",
    )

    parser.add_argument(
        "--stem",
        default="firefly",
        help="Filename prefix",
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--reference-image",
        type=Path,
        default=None,
        help="Reference image for browser generation",
    )

    parser.add_argument(
        "--login-only",
        action="store_true",
    )

    parser.add_argument(
        "--headless",
        action="store_true",
    )

    parser.add_argument(
        "--chrome",
        action="store_true",
        help="Use installed Google Chrome (browser mode)",
    )

    parser.add_argument(
        "--chromium",
        action="store_true",
        help="Force Playwright Chromium instead of Google Chrome",
    )

    parser.add_argument(
        "--cdp",
        nargs="?",
        const="http://127.0.0.1:9222",
        default=None,
        help="Attach to Chrome with remote debugging "
        "(recommended for Adobe login)",
    )

    parser.add_argument(
        "--variations",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--width",
        type=int,
        default=2048,
    )

    parser.add_argument(
        "--height",
        type=int,
        default=1152,
    )

    parser.add_argument(
        "--sync",
        action="store_true",
    )

    args = parser.parse_args(argv)

    if args.api:
        from firefly_client.api import generate_images

        if args.login_only:
            print(
                "--login-only only applies to browser mode",
                file=sys.stderr,
            )
            return 2

        if not args.prompt and not args.prompt_file:
            parser.error(
                "--api requires --prompt or --prompt-file"
            )

        if args.prompt_file is not None:
            path = (
                args.prompt_file
                if args.prompt_file.is_file()
                else ROOT / args.prompt_file
            )
            prompt = path.read_text(encoding="utf-8").strip()
        else:
            prompt = args.prompt.strip()

        print(
            f"Prompt length: {len(prompt)} characters",
            flush=True,
        )
        print(
            "Sending prompt to Adobe Firefly API…",
            flush=True,
        )

        try:
            results = generate_images(
                prompt,
                out_dir=args.out_dir,
                stem=args.stem,
                num_variations=args.variations,
                width=args.width,
                height=args.height,
                use_async=not args.sync,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        print(
            json.dumps(
                {
                    "mode": "api",
                    "images": [
                        {
                            "path": str(item.path),
                            "seed": item.seed,
                        }
                        for item in results
                    ],
                },
                indent=2,
            )
        )

        return 0

    from firefly_client import browser as browser_mod

    browser_argv: list[str] = []

    if args.login_only:
        browser_argv.append("--login-only")

    if args.prompt:
        browser_argv.extend(
            [
                "--prompt",
                args.prompt,
            ]
        )

    if args.prompt_file:
        browser_argv.extend(
            [
                "--prompt-file",
                str(args.prompt_file),
            ]
        )

    if args.stem:
        browser_argv.extend(
            [
                "--stem",
                args.stem,
            ]
        )

    if args.out_dir:
        browser_argv.extend(
            [
                "--out-dir",
                str(args.out_dir),
            ]
        )

    if args.reference_image:
        browser_argv.extend(
            [
                "--reference-image",
                str(args.reference_image),
            ]
        )

    if args.headless:
        browser_argv.append("--headless")

    if args.chrome:
        browser_argv.append("--chrome")

    if args.chromium:
        browser_argv.append("--chromium")

    if args.cdp is not None:
        browser_argv.extend(
            [
                "--cdp",
                args.cdp,
            ]
        )

    if (
        not args.login_only
        and not args.prompt
        and not args.prompt_file
    ):
        parser.error(
            "Provide --prompt, --prompt-file, or --login-only"
        )

    return browser_mod.main(browser_argv)


if __name__ == "__main__":
    raise SystemExit(main())