# Member 2 classroom storyboard workflow

This branch adds the seven classroom/storyboard cases to the existing Firefly + OpenCV + pytest project.

## Prepare

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
```

Place the original student image at:

```text
evidence/images/classroom/student_reference.png
```

## Generate with the existing browser client

Start the supplied Chrome helper, sign in manually, and leave Chrome open:

```bash
./scripts/start_chrome_for_firefly.sh
```

Then, in another terminal:

```bash
source .venv/bin/activate
python scripts/run_member2_classroom.py --login-only
python scripts/run_member2_classroom.py
```

The downloaded outputs are saved in:

```text
evidence/images/classroom/
```

The runner uses the existing browser client and manual login. It does not automate passwords, MFA, or CAPTCHA.

## Validate

Fill in `evidence/classroom_manual_reviews.csv` after reviewing the generated images. Then run:

```bash
pytest -q tests/test_classroom_storyboard.py
```

The automated report is written to:

```text
evidence/classroom_validation_report.json
```

Automated checks include image readability, 16:9 aspect ratio, minimum width, face detection, SFace similarity against the reference image, blur measurement, and duplicate detection. Classroom actions, emotions, clothing, backpack, mole, and continuity remain manual-review fields.
