#!/bin/zsh
# Member 3 – live end-to-end demo (for screen recording, no audio: every step prints a caption).
# Runs everything for real, from scratch. Press Enter to advance between steps.
#
#   The demo opens Chrome + Adobe Firefly itself (step 1). Login is done by the user if needed.
#   Run:          ./scripts/demo_member3_live.sh                 (press Enter between steps)
#   Hands-free:   DEMO_AUTO=8 DEMO_CASE=V06 DEMO_GENERATE=yes ./scripts/demo_member3_live.sh
#                 (8-second pause per step; DEMO_GENERATE=yes clicks Generate = uses Adobe credits)

cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD
PY="$ROOT/.venv/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONWARNINGS=ignore
RUN=Demo_Run
B=$'\e[1m'; C=$'\e[1;36m'; Y=$'\e[1;33m'; G=$'\e[1;32m'; R=$'\e[0m'
STEP=0

banner() {   # banner "title" "line" "line" ...
  STEP=$((STEP + 1))
  clear
  printf "${C}%s${R}\n" "══════════════════════════════════════════════════════════════════════════════════"
  printf "${C}  STEP %d  ·  %s${R}\n" $STEP "$1"
  printf "${C}%s${R}\n" "══════════════════════════════════════════════════════════════════════════════════"
  shift
  for line in "$@"; do printf "  ${B}%s${R}\n" "$line"; done
  echo
}
run() {      # run "command" – shows the command, then runs it (filters native-library log noise)
  printf "${G}\$ %s${R}\n" "$1"
  eval "$1" 2>&1 | grep -v -E "^(INFO:|W0000|I0000|WARNING: All log|WARNING: \[model_load|Using a slow image processor)"
  echo
}
pause() {
  if [[ -n "$DEMO_AUTO" ]]; then printf "${Y}  ▶ next step in %s s …${R}\n" "$DEMO_AUTO"; sleep "$DEMO_AUTO"
  else printf "${Y}  ▶ Press Enter to continue …${R}"; read -r; fi
}
front() { osascript -e "tell application \"$1\" to activate" >/dev/null 2>&1; }
back()  { front "Visual Studio Code"; }          # the demo runs in the VS Code integrated terminal
CODE="/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code"
show()  { printf "${G}  (opening in editor: %s)${R}\n" "$*"; "$CODE" -r "$@" >/dev/null 2>&1; sleep 2; }

# ------------------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------------------
banner "Open Adobe Firefly" \
  "Start Google Chrome with a remote-debugging port (same helper pattern as Member 2) and open" \
  "https://firefly.adobe.com/generate/video. Playwright will attach to this window over CDP." \
  "Login is never automated: if Firefly asks, the user signs in in this window."
if curl -s -m 2 http://127.0.0.1:9222/json/version >/dev/null; then
  echo "  Chrome with debugging port 9222 is already running."
else
  printf "${G}\$ %s${R}\n" "./scripts/start_chrome_for_firefly_video.sh &"
  nohup ./scripts/start_chrome_for_firefly_video.sh >/dev/null 2>&1 &
  for i in {1..30}; do curl -s -m 1 http://127.0.0.1:9222/json/version >/dev/null && break; sleep 1; done
fi
sleep 6
front "Google Chrome"
sleep 4
show firefly_client/video_browser.py
run "$PY scripts/run_member3_video_generation.py --login-only"
sleep 4
back
pause

# ------------------------------------------------------------------------------------------------
banner "Test cases and test data" \
  "Prompts are stored verbatim from the execution log (prompts/video_continuity/V01–V07.txt)." \
  "manifest.json holds each case: start/end frames, duration, requirements, 3D model classes."
show prompts/video_continuity/manifest.json prompts/video_continuity/V06.txt
run "ls prompts/video_continuity/ evidence/videos/member3/reference_frames/"
run "cat prompts/video_continuity/V06.txt"
run "$PY - <<'P'
import json
m = json.load(open('prompts/video_continuity/manifest.json'))
print(f\"{'case':10} {'context':8} {'first frame':20} {'last frame':20} {'dur':4} requirements\")
for c in m['cases']:
    print(f\"{c['case_id']:10} {c['context']:8} {c['first_frame']:20} {str(c['last_frame']):20} {c['duration_s']:<4} {' '.join(r[3:] for r in c['requirements'])}\")
print('\nContexts:', m['contexts']); print('Inputs:  ', m['inputs']); print('Outputs: ', m['outputs'])
P"
pause

# ------------------------------------------------------------------------------------------------
banner "Self-tests of the validator" \
  "Before testing Firefly, the oracle is tested itself: synthetic crossfades, cuts and freezes must be" \
  "detected, clean pans / moving objects must NOT be flagged; corrupt or missing files never PASS."
show tests/test_video_framework_selftest.py
run "$PY -m pytest tests/test_video_framework_selftest.py -v"
pause

# ------------------------------------------------------------------------------------------------
banner "Firefly automation – generate a test video" \
  "Same approach as Member 2: Playwright attaches to the signed-in Chrome (CDP port 9222)." \
  "It clears the form, selects Veo 3.1 · 1080p · 16:9 · 24 FPS · duration · audio off," \
  "uploads the START and END frames from the execution log, pastes the prompt verbatim," \
  "clicks Generate, waits, downloads the MP4 and checks it is 1920x1080 / 24 fps / right length."
if [[ -n "$DEMO_AUTO" ]]; then
  CASE=${DEMO_CASE:-V06}; OK=${DEMO_GENERATE:-no}
  printf "  Case: %s · click Generate (uses about 400 Adobe credits): %s\n" "$CASE" "$OK"
else
  printf "  Case to generate [V06]: "; read -r CASE; CASE=${CASE:-V06}
  printf "  ${Y}Click Generate in Firefly? This uses Adobe credits (about 400). [y/N]: ${R}"; read -r OK
fi
FLAG=""; [[ "$OK" == [yY]* ]] && FLAG="--allow-credits"
[[ -z "$FLAG" ]] && echo "  → dry run: the form is filled but Generate is not clicked."
pause
show scripts/run_member3_video_generation.py
front "Google Chrome"
run "$PY scripts/run_member3_video_generation.py --start $CASE --stop $CASE $FLAG"
back
run "ls -la evidence/videos/member3/generated/"
pause

# ------------------------------------------------------------------------------------------------
NUM=${CASE#V0}; NUM=${NUM#V}
GEN="evidence/videos/member3/generated/V${NUM}_video.mp4"
if [[ -n "$FLAG" && -f "$GEN" ]]; then
  banner "Validate the newly generated video" \
    "The same automated oracle checks the new Firefly output: metadata (ffprobe), every frame decoded," \
    "identity (YuNet+SFace), tracking (YOLO+ByteTrack), pose (MediaPipe), cuts/ghosting (OpenCV, SSIM," \
    "optical flow, PySceneDetect), attributes/actions (CLIP, X-CLIP) → requirement verdicts."
  run "$PY scripts/run_member3_video.py validate --case M3-$CASE --video-dir evidence/videos/member3/generated --run-label Demo_Generated_$CASE --no-latest"
  run "open evidence/video_runs/Demo_Generated_$CASE/M3-$CASE/timeline.jpg"
  pause
  back
fi

# ------------------------------------------------------------------------------------------------
banner "Automated validation of all 8 test videos" \
  "V1–V6 and the V7 duration variants (4 s, 6 s; 8 s = V6). Every frame of every MP4 is analysed." \
  "Each requirement M3-R1..R9 gets PASS / PASS (minor) / FAIL / INCONCLUSIVE with timestamps and evidence."
show video_checks/decision.py
run "$PY scripts/run_member3_video.py validate --run-label $RUN --no-latest"
pause

# ------------------------------------------------------------------------------------------------
banner "Evidence produced automatically" \
  "For each video: timeline contact sheet, every frame around each suspicious moment, per-frame CSV." \
  "Opening V4 (double image at 5.0 s) and V2 (crossfade at 6.3 s) – detected without any human review."
run "ls evidence/video_runs/$RUN/M3-V04/"
run "open evidence/video_runs/$RUN/M3-V04/window_*.jpg evidence/video_runs/$RUN/M3-V02/window_*.jpg"
pause
back

# ------------------------------------------------------------------------------------------------
banner "Repeatable execution" \
  "This run is compared with Video_Run_1, an earlier independent run of the same scripts." \
  "Identical verdicts = the automation is repeatable."
run "$PY scripts/run_member3_video.py compare evidence/Video_Run_1.json evidence/$RUN.json --out evidence/repeatability_demo.json"
pause

# ------------------------------------------------------------------------------------------------
banner "Pytest – executable test cases" \
  "One test per video × requirement, plus metadata, reference frames, scenario verdict and V7 duration." \
  "FAIL = defect in the Firefly video · SKIPPED = INCONCLUSIVE or not applicable (reason printed)."
show tests/test_video_continuity.py
run "M3_REPORT=evidence/$RUN.json $PY -m pytest tests/test_video_continuity.py -v -rf"
pause

# ------------------------------------------------------------------------------------------------
banner "Reports – 3D coverage, defects, cost" \
  "Coverage: every context × input × output cell of the Deliverable 2A model is executed automatically."
run "$PY scripts/run_member3_video.py reports evidence/$RUN.json"
run "column -s, -t < evidence/member3_coverage_report.csv | cut -c1-150 | head -30"
run "column -s, -t < evidence/member3_bug_report.csv | cut -c1-170"
run "column -s, -t < evidence/member3_automation_cost.csv | cut -c1-120"
pause

# ------------------------------------------------------------------------------------------------
banner "Post-hoc comparison with the manual execution log" \
  "Manual results are read only now, after the independent automated run."
run "$PY scripts/run_member3_video.py compare-history --report evidence/$RUN.json"
pause

# ------------------------------------------------------------------------------------------------
banner "AiTestAgent export" \
  "The 3D test model, decision table, test cases, test data and results are exported for AiTestAgent," \
  "generated from the same manifest and run report that the automation executed."
show scripts/export_member3_aitestagent.py
run "$PY scripts/export_member3_aitestagent.py --report evidence/$RUN.json"
run "head -5 aitestagent/member3/decision_table.csv | cut -c1-160"
run "head -8 aitestagent/member3/test_results.csv | cut -c1-160"
pause

# ------------------------------------------------------------------------------------------------
banner "Done" \
  "Everything above ran live from scripts in the team repository:" \
  "  scripts/run_member3_video_generation.py   Firefly generation (Playwright, start + end frames)" \
  "  scripts/run_member3_video.py              validate · repeat · compare · reports · compare-history" \
  "  tests/test_video_continuity.py            pytest over all videos and requirements" \
  "  tests/test_video_framework_selftest.py    validator self-tests"
