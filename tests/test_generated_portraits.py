"""pytest checks for the three generated life-stage portraits."""

from pathlib import Path

import cv2
import pytest

from image_checks.oracle import CASES, ROOT, SFACE_COSINE_THRESHOLD, PortraitOracle

NEGATIVE_IMAGES = (
    "evidence/images/collected/01_rejected_Night_in_the_Park_jpg.jpg",
    "evidence/images/collected/06_rejected_Battered_Man_jpg.jpg",
    "evidence/images/diagrams/input-tree.png",
    "evidence/images/augmented/00_original.png",
)


@pytest.fixture(scope="module")
def oracle():
    return PortraitOracle()


@pytest.fixture(scope="module")
def portraits(oracle):
    return {case["id"]: oracle.observe(ROOT / case["path"]) for case in CASES}


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_generated_portrait_matches_requested_age(oracle, portraits, case):
    observed = portraits[case["id"]]
    verdict = oracle.verdict(observed, case["expected_band"])
    assert verdict.passed, (
        f"{case['id']} measured {observed.age_band}; " + "; ".join(verdict.reasons)
    )
    assert observed.age_band == case["expected_band"]
    assert observed.face_count == 1
    assert observed.text_rows == 0


@pytest.mark.parametrize(
    ("case_id", "wrong_band"),
    [
        ("LS-AGE-22", "elderly"),
        ("LS-AGE-22", "middle-age"),
        ("LS-AGE-45", "elderly"),
        ("LS-AGE-45", "young-adult"),
        ("LS-AGE-75", "young-adult"),
        ("LS-AGE-75", "middle-age"),
    ],
)
def test_wrong_age_label_fails(oracle, portraits, case_id, wrong_band):
    verdict = oracle.verdict(portraits[case_id], wrong_band)
    assert not verdict.passed
    assert any("age band" in reason for reason in verdict.reasons)


def test_same_person_across_the_three_ages(oracle, portraits):
    pairs = (
        ("LS-AGE-22", "LS-AGE-45"),
        ("LS-AGE-45", "LS-AGE-75"),
        ("LS-AGE-22", "LS-AGE-75"),
    )
    for left_id, right_id in pairs:
        score = oracle.same_person_score(portraits[left_id], portraits[right_id])
        assert score >= SFACE_COSINE_THRESHOLD, (
            f"{left_id} vs {right_id} cosine {score:.3f} is below {SFACE_COSINE_THRESHOLD}"
        )


def test_aging_cues_increase_with_requested_age(portraits):
    young = portraits["LS-AGE-22"]
    middle = portraits["LS-AGE-45"]
    elderly = portraits["LS-AGE-75"]
    assert young.age_band == "young-adult"
    assert middle.age_band == "middle-age"
    assert elderly.age_band == "elderly"
    assert elderly.hair_silver > middle.hair_silver + 0.25
    assert young.texture < middle.texture


def test_readable_sign_fails_the_portrait(oracle, portraits):
    image = cv2.imread(str(ROOT / "evidence/images/life-stage/LS-AGE-22.jpg"))
    cv2.rectangle(image, (30, 8), (860, 110), (250, 250, 250), -1)
    cv2.putText(
        image,
        "STUDENT CENTER",
        (50, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.6,
        (15, 15, 15),
        3,
        cv2.LINE_AA,
    )
    observed = oracle.observe(image)
    verdict = oracle.verdict(observed, "young-adult")
    assert observed.text_rows > 0
    assert not verdict.passed
    assert any("readable text" in reason for reason in verdict.reasons)
    assert portraits["LS-AGE-22"].text_rows == 0


@pytest.mark.parametrize("relative", NEGATIVE_IMAGES)
def test_non_portrait_fails(oracle, relative):
    path = Path(relative)
    assert (ROOT / path).is_file()
    observed = oracle.observe(ROOT / path)
    verdict = oracle.verdict(observed, "young-adult")
    assert not verdict.passed
