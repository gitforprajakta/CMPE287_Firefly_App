# Member 3 – Firefly video temporal continuity (V1–V7)

Owner: Member 3 (Group 5, CMPE 287). Application under test: Adobe Firefly Image-to-Video
(Google Veo 3.1, 1080p, 16:9, 24 fps, audio off). Requirements M3-R1…R9, contexts C8–C11,
inputs I1–I6, outputs O1–O6 (Deliverable 2A, Table M3-1).

Everything below runs from a terminal. Verdicts come from Python code using local models only.
There is no manual review step and no manual-review CSV, and no external generative-AI API is called.

## 1. Layout

| Path | Purpose |
|---|---|
| `prompts/video_continuity/V01.txt … V07.txt` | Prompts, verbatim from the Member 3 execution log |
| `prompts/video_continuity/manifest.json` | Cases, settings, reference frames, requirement mapping, 3-D coverage classes |
| `evidence/videos/member3/*.mp4` | The 8 generated MP4s under test (V7 8 s = V6 output) |
| `evidence/videos/member3/reference_frames/` | First/last keyframes uploaded to Firefly |
| `firefly_client/video_browser.py` | Playwright-over-CDP Generate Video client (inspect / dry-run / live) |
| `scripts/run_member3_video_generation.py` | Runs V1–V7 through Firefly with the execution-log start/end frames |
| `scripts/demo_member3_live.sh` | Live end-to-end demo script (used for the demo recording) |
| `scripts/start_chrome_for_firefly_video.sh` | Chrome on port 9222 opened at Generate Video (you sign in) |
| `video_checks/video_oracle.py` | FFprobe/FFmpeg metadata, full decode, YOLOv8 + ByteTrack, YuNet/SFace, MediaPipe Pose, PySceneDetect, SSIM |
| `video_checks/temporal_continuity.py` | Cuts, crossfade/ghost blend fit, freezes, lighting, Farneback flow, dense window analysis |
| `video_checks/semantic_validator.py` | CLIP ViT-B/16 attributes/scenes, X-CLIP action order (PyTorch + Transformers, local) |
| `video_checks/decision.py` | Requirement rules → PASS / PASS (minor) / FAIL / INCONCLUSIVE / BLOCKED |
| `video_checks/pipeline.py` | Runs all cases, writes evidence and reports |
| `scripts/run_member3_video.py` | CLI: validate, repeat, compare, reports, compare-history, generate |
| `scripts/fetch_member3_models.py` | One-off model download (CLIP / X-CLIP to `.hf_cache/`) |
| `tests/test_video_continuity.py` | Parameterised pytest over the 8 videos |
| `tests/test_video_framework_selftest.py` | Oracle self-tests on synthetic and invalid inputs |

## 2. Setup (once)

```bash
cd CMPE287_Firefly_App
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg                      # ffmpeg + ffprobe on PATH
python scripts/fetch_member3_models.py   # ~2 GB, then everything runs offline
```

## 3. Validate the existing videos (no credits)

```bash
python scripts/run_member3_video.py validate                 # all 8 → evidence/video_validation_report.{json,csv}
python scripts/run_member3_video.py validate --case M3-V02   # one case
python scripts/run_member3_video.py repeat                   # Video_Run_1 + Video_Run_2 + repeatability_report.json
python scripts/run_member3_video.py compare-history --report evidence/Video_Run_1.json   # post-hoc only
```

Pytest:

```bash
pytest tests/test_video_framework_selftest.py -v                          # ~3 s, oracle self-checks
pytest tests/test_video_continuity.py -v                                  # runs the full oracle (~3 min)
M3_REPORT=evidence/Video_Run_1.json pytest tests/test_video_continuity.py -v -rs   # assert on a saved run
```

How verdicts map to pytest outcomes:
- PASS and PASS (minor) → passed.
- FAIL → failed, with the reason and timestamps.
- INCONCLUSIVE and BLOCKED → **skipped**, with the reason. `-rs` prints the reasons. They are never counted as passes.

INCONCLUSIVE means the libraries measured something, but the result neither confirms nor refutes the requirement. It is deliberately not mapped to PASS (minor) or FAIL; a person must judge these. Every case where the rules return INCONCLUSIVE is in `video_checks/decision.py`, and each one records the reason.

Evidence per run and case is written to `evidence/video_runs/<run>/<case>/` before any assertion runs:
- `case_result.json`, with every measurement and rule
- `frames.csv`, one row per frame
- `timeline.jpg`, a frame every 0.5 s
- `window_XX_*.jpg`, every frame of each suspicious window

## 4. Live generation in Firefly (needs your approval for credits)

```bash
./scripts/start_chrome_for_firefly_video.sh                                   # Chrome on port 9222; sign in yourself
python scripts/run_member3_video_generation.py --login-only                    # waits until you are signed in (never clicks)
python -m firefly_client.video_browser --inspect                              # screenshot + shadow-DOM control dump
python scripts/run_member3_video_generation.py --start V06 --stop V06         # dry run: form filled, Generate NOT clicked
python scripts/run_member3_video_generation.py --start V06 --stop V06 --allow-credits   # CONSUMES CREDITS (~400 per 8 s video)
python scripts/run_member3_video.py validate --case M3-V06 --video-dir evidence/videos/member3/generated --run-label generated_V06
```

Steps the client performs (`firefly_client/video_browser.py`, Playwright attached over CDP like Member 2's client):
1. Click "Clear all" to reset the form.
2. Select Veo 3.1, 1080p, Widescreen 16:9, and the duration. Each value is read back after it is selected. FPS is fixed at 24 by Firefly and is only checked. Audio is turned off.
3. Upload the start frame and, for V2–V6, the end frame named in the execution log, into the keyframe inputs.
4. Paste the prompt from the file and verify it was accepted verbatim.
5. Take step screenshots, then click Generate (only with `--allow-credits`).
6. Wait for the result. A screenshot is taken every 15 s and Firefly's "Can't load" error is detected.
7. Download the MP4 and accept it only if it is 1920x1080 and has the requested duration.
8. Record it in `generation_manifest.json`.

Screenshots, control dumps and logs go to `evidence/firefly_video_ui/`.

Login is never automated.

**Status:** executed live on 2 Dec 2026.
- V04 attempt: Firefly returned "Can't load", and the client detected it.
- V06: generated twice, at 20:48 and 21:14, downloaded and validated (`evidence/video_runs/generated_V06/`, `Demo_Generated_V06/`).

The other cases have been run as dry runs only, to save credits.

`scripts/demo_member3_live.sh` runs the whole flow end to end for the demo recording: open Firefly, test data, self-tests, live generation, validation, repeatability, pytest, reports, history comparison and AiTestAgent export.

## 5. How each requirement is decided

Rule texts are in `video_checks/decision.py::DECISION_RULES` and are copied into every report. Thresholds are in `THRESHOLDS`, `DENSE_THRESHOLDS`, `PERCEPTION_THRESHOLDS` and `SEMANTIC_THRESHOLDS`, also copied into every report.

| Req | Evidence | Main tools |
|---|---|---|
| R1 identity | SFace cosine of the frontal student face vs. the reference, every frame where it is detected | YuNet, SFace, YOLO + ByteTrack |
| R2 appearance | Attribute timelines, gated by viewpoint and visibility, self-calibrated on anchor frames | CLIP, MediaPipe Pose |
| R3 action / direction | Approach toward the camera, end-frame NCC, X-CLIP action order | YOLO track, X-CLIP |
| R4 continuity | Cuts, crossfade/ghost, teleports, duplicates, SSIM dips, flow residual | OpenCV, PySceneDetect, scikit-image |
| R5 natural motion | Freezes, pose stability, final interaction | MediaPipe, X-CLIP |
| R6 environment | Lab flicker/drift, scene-label order | OpenCV, CLIP |
| R7 objects | Backpack/notebook timeline (YOLO OR CLIP) | YOLO, CLIP |
| R8 artifacts | Severe ghosting, duplicated student | blend fit, YOLO |
| R9 duration (V7) | R3/R4/R8 at 4, 6 and 8 s | derived |

Scenario precedence is FAIL > BLOCKED > INCONCLUSIVE > PASS (minor) > PASS. A metadata failure always fails the scenario.

## 6. Independence and rule-change log

The evaluator never reads `evidence/member3_historical_results.json` or any bug IDs; the self-test checks this. The historical results are used only by `compare-history`, after a run has finished.

The rules were developed on synthetic clips and on the 8 videos during debugging, so this is not a blind study. Changes made after looking at debug output on the real videos:

1. **R4/R8 minor ghosting.** Blend-like runs covering < 15% of the frame map to PASS (minor) instead of FAIL. Reasons: the R8 wording says "severe", and 2A defines PASS (minor).
2. **Student tracking.** The tracker keeps the established ByteTrack ID, after a track switch to a background person in V6. Mechanism bug.
3. **Face association.** Only frontal faces inside a lavender-confirmed student box are scored. This fixed background faces producing false identity drops. Mechanism bug.
4. **Attribute viewpoint gating and anchor self-calibration (R2/R7).** CLIP attributes are only judged when visible, and only if CLIP recognises them on the anchor frames. This fixed false "absent" readings from the back view.
5. **R7 absence.** Absence is only asserted when the CLIP attribute passed self-calibration. R2 PASS needs ≥ 2 usable anchors including one clothing item. This removed R7 FAILs driven by an uncalibrated attribute.
6. **X-CLIP single-action contrast phrases.** A softmax over one phrase is always 1.

7. **Verdict scale (tried, then reverted).** INCONCLUSIVE was briefly mapped to PASS (minor) to match the 2A three-value scale. It was reverted at the user's decision, because it reported four videos the manual log documents as failing as passes. Mapping to FAIL was also rejected: it would fail all 8 videos, including the two manual passes. INCONCLUSIVE is kept as an explicit "a person must judge this" outcome.

After change 6 the measurement rules were frozen. Video_Run_1 and Video_Run_2 used identical code, thresholds and manifest; the report records their hashes.

## 7. Known limitations

- R1 needs a frontal face. When she is seen only from behind, R1 is INCONCLUSIVE, not PASS.
- CLIP attribute recognition is weak for small or back-view crops. Such attributes are excluded rather than guessed, so R2 is often INCONCLUSIVE.
- X-CLIP is a Kinetics-400 zero-shot model, and actions like "greets classmates" are only approximated. When it can't confirm the action order, R3 and R5 are INCONCLUSIVE.
- Apple MPS kernels are not bit-exact. Repeatability is measured, not assumed; see `repeatability_report.json`.
- The ghost/crossfade detector found nothing in V7-4s or V7-6s, though the manual log reports ghosting there. It also missed V05's notebook appearance (R7 PASS) and V01's initial reversal. These are recorded as automation misses; the thresholds were not changed to match the log.

## 8. AiTestAgent

```bash
python scripts/export_member3_aitestagent.py --report evidence/Video_Run_1.json
```

This writes `aitestagent/member3/`:
- the context, input and output models
- the decision table
- test cases, with traceability to pytest IDs
- test data, including the verbatim prompts
- test results from the run

All of it is generated from the manifest and the run report. Import these files into AiTestAgent (`http://45.24.221.68:8080/`).

During development the host answered ping, but TCP 8080 timed out from this machine. The import has therefore **not** been performed, and no AiTestAgent screenshots or exports exist yet.
