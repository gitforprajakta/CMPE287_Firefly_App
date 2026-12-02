"""OpenCV/SFace checks for the Member 2 classroom storyboard."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from image_checks.oracle import MODEL_DIR, SFACE_COSINE_THRESHOLD, YUNET, SFACE

ROOT = Path(__file__).resolve().parents[1]
CASE_IDS = [f"E{i:02d}" for i in range(1, 8)]


@dataclass
class ClassroomResult:
    test_id: str
    path: str
    exists: bool
    readable: bool
    width: int | None
    height: int | None
    aspect_ratio: float | None
    aspect_pass: bool
    face_count: int | None
    main_face_similarity: float | None
    similarity_pass: bool | None
    blur_score: float | None
    duplicate_hash: str | None
    objective_status: str
    manual_feature_verdict: str = "NOT_REVIEWED"
    review_note: str = ""


def _hash(image: np.ndarray) -> str:
    small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (8, 8))
    mean = float(small.mean())
    bits = "".join("1" if int(v) >= mean else "0" for v in small.flatten())
    return f"{int(bits, 2):016x}"


class ClassroomOracle:
    def __init__(self, reference_path: Path):
        if not YUNET.is_file() or not SFACE.is_file():
            raise FileNotFoundError("YuNet/SFace models are missing from image_checks/models.")
        self.detector = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.8, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(SFACE), "")
        reference = cv2.imread(str(reference_path))
        if reference is None:
            raise FileNotFoundError(f"Reference image not found/readable: {reference_path}")
        self.reference_embedding = self._largest_face_embedding(reference)

    def _faces(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image)
        return np.empty((0, 15), dtype=np.float32) if faces is None else faces

    def _largest_face_embedding(self, image: np.ndarray) -> np.ndarray | None:
        faces = self._faces(image)
        if len(faces) == 0:
            return None
        face = faces[np.argmax(faces[:, 2] * faces[:, 3])]
        aligned = self.recognizer.alignCrop(image, face)
        return self.recognizer.feature(aligned)

    def evaluate(self, test_id: str, path: Path) -> ClassroomResult:
        relative = str(path.relative_to(ROOT))
        if not path.exists():
            return ClassroomResult(test_id, relative, False, False, None, None, None, False, None, None, None, None, "FAIL")
        image = cv2.imread(str(path))
        if image is None:
            return ClassroomResult(test_id, relative, True, False, None, None, None, False, None, None, None, None, "FAIL")
        height, width = image.shape[:2]
        ratio = width / height if height else 0.0
        faces = self._faces(image)
        similarity = None
        if len(faces) and self.reference_embedding is not None:
            face = faces[np.argmax(faces[:, 2] * faces[:, 3])]
            aligned = self.recognizer.alignCrop(image, face)
            embedding = self.recognizer.feature(aligned)
            similarity = float(self.recognizer.match(self.reference_embedding, embedding, cv2.FaceRecognizerSF_FR_COSINE))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        aspect_pass = abs(ratio - 16 / 9) <= 0.08
        similarity_pass = similarity is not None and similarity >= SFACE_COSINE_THRESHOLD
        objective_pass = aspect_pass and width >= 640 and len(faces) >= 1 and bool(similarity_pass)
        return ClassroomResult(
            test_id, relative, True, True, width, height, round(ratio, 6), aspect_pass,
            int(len(faces)), None if similarity is None else round(similarity, 6), bool(similarity_pass),
            round(blur, 2), _hash(image), "PASS" if objective_pass else "FAIL"
        )


def load_manual_reviews(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        return {row["test_id"]: row for row in csv.DictReader(file)}


def run_classroom_validation(root: Path = ROOT) -> dict:
    reference = root / "evidence/images/classroom/student_reference.png"
    output_dir = root / "evidence/images/classroom"
    oracle = ClassroomOracle(reference)
    manual = load_manual_reviews(root / "evidence/classroom_manual_reviews.csv")
    results = []
    seen: dict[str, str] = {}
    for test_id in CASE_IDS:
        result = oracle.evaluate(test_id, output_dir / f"{test_id}.png")
        if result.duplicate_hash and result.duplicate_hash in seen:
            result.objective_status = "FAIL"
            result.review_note = f"Duplicate of {seen[result.duplicate_hash]}"
        elif result.duplicate_hash:
            seen[result.duplicate_hash] = test_id
        review = manual.get(test_id, {})
        result.manual_feature_verdict = review.get("manual_feature_verdict", "NOT_REVIEWED")
        result.review_note = review.get("review_note", result.review_note)
        results.append(asdict(result))
    report = {
        "test_suite": "Member 2 classroom storyboard",
        "objective_pass": sum(r["objective_status"] == "PASS" for r in results),
        "objective_fail": sum(r["objective_status"] == "FAIL" for r in results),
        "reference_image": str(reference.relative_to(root)),
        "identity_threshold": SFACE_COSINE_THRESHOLD,
        "limitation": "SFace supports identity similarity; classroom action, emotion, clothing, mole, and continuity require manual review.",
        "results": results,
    }
    report_path = root / "evidence/classroom_validation_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
