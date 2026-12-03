"""Pytest suite for Member 2 classroom storyboard images."""

import pytest

from image_checks.classroom_storyboard import CASE_IDS, ROOT, run_classroom_validation


@pytest.fixture(scope="module")
def report():
    reference = ROOT / "evidence/images/classroom/student_reference.png"
    outputs = [ROOT / "evidence/images/classroom" / f"{case}.png" for case in CASE_IDS]
    if not reference.is_file() or not all(path.is_file() for path in outputs):
        pytest.skip("Member 2 images/reference are not present yet; generate or copy them first.")
    return run_classroom_validation(ROOT)


def test_classroom_objective_checks(report):
    failures = [r for r in report["results"] if r["objective_status"] != "PASS"]
    assert not failures, f"Member 2 objective failures: {failures}"


def test_manual_review_is_recorded(report):
    reviewed = [r for r in report["results"] if r["manual_feature_verdict"] != "NOT_REVIEWED"]
    assert reviewed, "Fill evidence/classroom_manual_reviews.csv with human feature review results."
