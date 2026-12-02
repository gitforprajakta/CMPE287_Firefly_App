#!/bin/zsh
# Start a dedicated Google Chrome that Playwright can attach to.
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
  echo "Then run: python -m firefly_client --cdp http://127.0.0.1:$PORT --login-only"
  exit 0
fi

echo "Starting Google Chrome with remote debugging on port $PORT…"
echo "1) In that Chrome window, go to https://firefly.adobe.com and Sign in."
echo "2) When you see the Generate page, leave Chrome open."
echo "3) In another terminal run:"
echo "   python -m firefly_client --cdp http://127.0.0.1:$PORT --login-only"
echo "   or generate:"
echo "   python -m firefly_client --cdp http://127.0.0.1:$PORT --prompt-file prompts/childhood_happy.txt --stem LS-AGE-05"
echo

exec "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --remote-debugging-port="$PORT" \
  --user-data-dir="$PROFILE" \
  --no-first-run \
  --no-default-browser-check \
  "https://firefly.adobe.com/generate/image"
