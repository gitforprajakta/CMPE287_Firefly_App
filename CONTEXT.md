# CMPE287 Firefly / AITest — Project Context

Course: **CMPE 287 Software Quality Assurance / Testing** (SJSU)  
Team: **Group 5**  
AI feature under test: **Adobe Firefly Text-to-Image** (character consistency / life-stage aging)  
Automation stack in this repo: **Python + pytest + OpenCV (YuNet + SFace)**

This repo was assembled from the local **AITest Project** plus related course materials so everything needed for Deliverable 3 lives in one place.

---

## What this project is

You are testing Adobe Firefly’s ability to keep the **same person** across age/scene prompts (life-stage portraits), using:

1. **AiTestAgent** (course tool at `http://45.24.221.68:8080`) for 3D test modeling (input × context × output), data collection, and earlier deliverables.
2. **Local pixel oracles** in this repo that automatically score generated images (face count, age band, skin, outdoor scene, same-person identity, concert scene cues).

Primary goal modeled in AiTestAgent: **G#2** life-stage / same-person consistency with rules **R01–R12**.

---

## Repo layout

```
.
├── image_checks/          # Pixel oracles (YuNet face detect, SFace identity, scene metrics)
│   ├── oracle.py          # Life-stage portrait checker (LS-AGE-22/45/75)
│   ├── concert_case.py    # TC-SU-01 Stanford concert wide-shot checker
│   ├── __main__.py        # Writes evidence/image_validation_report.json
│   └── models/            # YuNet + SFace ONNX weights
├── tests/                 # pytest suite
│   ├── test_generated_portraits.py
│   └── test_stanford_concert.py
├── evidence/
│   ├── image_validation_report.json
│   ├── concert_validation_report.json
│   └── images/
│       ├── life-stage/    # LS-AGE-22, LS-AGE-45, LS-AGE-75
│       ├── concert/       # TC-SU-01
│       ├── disneyland/    # TC-DL-01..03 (present; not yet scripted)
│       ├── collected/     # Negative / rejected examples
│       ├── diagrams/      # Input-tree diagram
│       └── augmented/
├── references/            # Prior deliverables, proposal, evidence packs, AiTestAgent overview
│   ├── Project/           # Full course Project folder copy
│   ├── 2B.docx
│   └── AiTestAgent_Overview.pptx.pdf
├── CMPE287_Deliverable2_AI_Function_Test.docx
├── CMPE287_Group5_AI_Testing_Presentation.pptx
├── CMPE287_Group5_Test_Automation_Presentation.pptx
├── requirements.txt
└── pytest.ini
```

Source copied from:  
`/Users/prajakta/Documents/MSSE Sem-2/CMPE287-Testing/AITest Project `  
(folder name has a trailing space)

---

## How to run the automation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Full suite (last known: 18 passed)
pytest -q

# Regenerate JSON reports
python -m image_checks
python -m image_checks.concert_case
```

Dependencies: `pytest`, `numpy`, `opencv-python-headless`.

---

## Generate a NEW image from Firefly (browser — recommended)

No Developer Console API keys. Playwright opens Chrome/Chromium on `firefly.adobe.com`.

```bash
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium

# 1) One-time sign-in (browser window opens — log into Adobe)
python -m firefly_client --browser --login-only

# 2) Generate from a prompt file
python -m firefly_client --browser --prompt-file prompts/childhood_happy.txt --stem LS-AGE-05
```

Session is stored in `.firefly_profile/`. Images land in `evidence/images/generated/`.

### Optional: Firefly Services API

Only if you have Developer Console Client ID + Secret:

```bash
cp .env.example .env   # fill credentials
python -m firefly_client --api --prompt-file prompts/childhood_happy.txt --stem LS-AGE-05
```

---

## Automated cases (current)

| ID | Image | What is checked | Status (last report) |
|---|---|---|---|
| LS-AGE-22 | life-stage portrait ~age 22 | 1 face, young-adult band, warm brown skin, outdoor green, 16:9, no text | pass |
| LS-AGE-45 | life-stage portrait ~age 45 | middle-age band + same constraints | pass |
| LS-AGE-75 | life-stage portrait ~age 75 | elderly (silver hair) + same constraints | pass |
| Same-person pairs | all three ages | SFace cosine ≥ 0.363 | all 3 pairs same |
| TC-SU-01 | Stanford outdoor concert | performer position, stage blue/purple, crowd lights, sandstone cue | pass |
| Negatives | rejected photos / diagram / wrong age label / painted sign | must fail | covered in pytest |

Disneyland images `TC-DL-01..03` are in `evidence/images/disneyland/` but **do not yet have pytest scripts**.

---

## Oracle rules (life-stage)

From `image_checks/oracle.py`:

- **Age band:** silver hair ≥ 0.35 → elderly; smooth texture + dark hair → young-adult; else middle-age
- **Pass constraints:** exactly 1 face (score ≥ 0.8), 16:9 aspect, width ≥ 640, warm medium-brown Lab skin, outdoor green ≥ 0.20, no readable text rows
- **Identity:** OpenCV SFace cosine threshold **0.363**

Concert checker (`concert_case.py`) is a separate wide-shot oracle (not the garden close-up checker).

---

## Deliverable history

| Deliverable | Focus | Where it lives |
|---|---|---|
| Proposal / selection | Firefly Text-to-Image | `references/Project/` |
| Deliverable 1 | Early evidence / screenshots | `references/Project/Deliverable 1/` |
| Deliverable 2A | Modeling / assignment writeup | `references/Project/Deliverable 2(A)/` |
| Deliverable 2B | AI function test report + evidence | `references/Project/2B/`, root docx |
| Presentations | AI testing + test automation drafts | root `*.pptx` |
| **Deliverable 3 (current)** | Test automation report + demo videos | **to produce** |

### Prior chat context (AITest workspace)

1. **AiTestAgent / Deliverable 2 work** ([AiTestAgent deliverable work](73178ecd-19ab-4bf6-b739-267821a61fb1))  
   Used `http://45.24.221.68:8080`, modeled G#2, collected/augmented data, generated evidence images, pushed for passing cases, saved reports/images into evidence.

2. **Deliverable 3 kickoff** ([Deliverable 3 requirements](6853b8c8-cf06-4132-9b61-316dfabf297f))  
   Rubric (4 pts): scripting (1) + repeatable execution (1) + 3D-model automation complexity (2). Need **Test Automation Report** + **demo videos** with narration/captions.

---

## Deliverable 3 — what still earns full marks

Already strong:

- Executable pytest scripts with automatic validation
- Repeatable local runs (`pytest -q`)
- JSON evidence reports
- Presentation draft with demo script outline

Gaps for the **2-point complexity** row:

1. Tie scripts explicitly to the **G#2 3D cube** (R01–R12 / TC01–TC07), not only extra scenes.
2. Script Disneyland cases and/or more Firefly scenes from the decision table.
3. State honest coverage: which cube cells are automated vs still manual (emotion, beauty mark, R10–R12).
4. Write a **new** Test Automation Report (strategy, scripts, results, cost, complexity, coverage).
5. Record **demo videos** with spoken AI narration + on-screen text showing pytest run, JSON results, and one deliberate fail.

Suggested demo outline (~5 min): rule → image → `pytest -q` (18 passed) → JSON measurement → deliberate fail → known limit (beauty mark / named identity not scored).

---

## Coverage notes (from earlier analysis)

Manual / modeled (Deliverable 2 style):

- Scenes: 7/7
- Rules: 9/12 ≈ 75%
- Full 3D grid: 7/294 ≈ 2.4%

Automated today: **lower** than the modeled numbers — mainly 3 life-stage ages + 1 concert + negatives. Do **not** mix automated coverage with modeled coverage in the report.

Extra scenes (concert, Disneyland) are useful demos but are **not** cells of the 7×294 G#2 grid unless mapped to rules.

---

## Key external references

- AiTestAgent UI: `http://45.24.221.68:8080` (JWT sign-in)
- Overview PDF: `references/AiTestAgent_Overview.pptx.pdf`
- Local source project: `Documents/MSSE Sem-2/CMPE287-Testing/AITest Project `
- Related course folder: `Documents/MSSE Sem-2/CMPE287-Testing/Project `
