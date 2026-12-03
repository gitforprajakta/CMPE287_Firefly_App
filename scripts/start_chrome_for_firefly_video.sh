#!/bin/zsh
# Start (Member 3, video) a dedicated Google Chrome that Playwright can attach to.
# Adobe login works here like a normal browser (unlike Playwright Chromium).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE="$ROOT/.firefly_chrome_debug"
PORT=9222

mkdir -p "$PROFILE"

# Chrome refuses a second instance on the same profile if already running.
if lsof -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Chrome debug port $PORT is already listening."
  echo "Open http://127.0.0.1:$PORT/json/version in a browser to confirm."
  echo "Then run: python scripts/run_member3_video_generation.py --login-only"
  exit 0
fi

echo "Starting Google Chrome with remote debugging on port $PORT…"
echo "1) In that Chrome window, go to https://firefly.adobe.com and Sign in."
echo "2) When you see the Generate page, leave Chrome open."
echo "3) In another terminal run:"
echo "   python scripts/run_member3_video_generation.py --login-only"
echo "   or fill the form for one case without generating (no credits):"
echo "   python scripts/run_member3_video_generation.py --start V01 --stop V01"
echo

exec "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --remote-debugging-port="$PORT" \
  --user-data-dir="$PROFILE" \
  --no-first-run \
  --no-default-browser-check \
  "https://firefly.adobe.com/generate/video"
