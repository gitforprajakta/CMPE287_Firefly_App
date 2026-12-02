# Firefly browser automation (no API keys)

Adobe login often **fails inside Playwright Chromium**. Use a normal Google Chrome window with remote debugging instead.

## Recommended path (works with Adobe Sign in)

### Terminal 1 — start Chrome

```bash
cd /Users/prajakta/Desktop/CMPE287_Firefly_App
chmod +x scripts/start_chrome_for_firefly.sh
./scripts/start_chrome_for_firefly.sh
```

In that Chrome window:

1. Click **Sign in**
2. Complete Adobe login (email / Google / MFA) like usual
3. Wait until you see the Firefly **Generate** page with the prompt box
4. **Leave Chrome open**

### Terminal 2 — attach and generate

```bash
cd /Users/prajakta/Desktop/CMPE287_Firefly_App
source .venv/bin/activate

# Confirm login is visible to the script
python -m firefly_client --cdp http://127.0.0.1:9222 --login-only

# Generate
python -m firefly_client --cdp http://127.0.0.1:9222 \
  --prompt-file prompts/childhood_happy.txt --stem LS-AGE-05
```

Images save to `evidence/images/generated/`.

## Why login failed before

- Playwright’s Chromium is marked as automation; Adobe/Google SSO often blocks or hangs.
- Login popups can open behind the window or get closed accidentally.
- Closing the automation window mid-login aborts the script.

## Fallback if Chrome helper won’t start

Quit **all** Chrome windows first, then rerun `./scripts/start_chrome_for_firefly.sh`.

Or try launching via Playwright’s Chrome channel:

```bash
python -m firefly_client --chrome --login-only
```

## Still stuck?

You can still generate manually in normal Firefly, download the image, put it in `evidence/images/…`, and run `pytest` — the oracle does not need live Firefly for scoring.
