"""TC-SU-01, the Stanford outdoor concert photograph."""

from image_checks.concert_case import IMAGE, measure, reasons
from image_checks.oracle import ROOT


def test_stanford_concert_matches_the_wide_shot_requirements():
    observed = measure(IMAGE)
    failed = reasons(observed)
    assert not failed, "; ".join(failed)
    assert observed.face_count >= 4
    assert observed.stage_blue >= 0.25
    assert observed.crowd_lights >= 500


def test_close_up_portrait_is_not_a_concert():
    observed = measure(ROOT / "evidence/images/life-stage/LS-AGE-22.jpg")
    failed = reasons(observed)
    assert failed
    assert any("stage blue-purple" in reason or "crowd light" in reason for reason in failed)
