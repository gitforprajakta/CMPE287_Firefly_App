"""OpenCV/SFace checks for the Member 2 classroom storyboard."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from image_checks.oracle import SFACE, SFACE_COSINE_THRESHOLD, YUNET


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
    scene_type: str
    classroom_score: float | None
    classroom_background_pass: bool | None
    objective_status: str
    manual_feature_verdict: str = "NOT_REVIEWED"
    review_note: str = ""


def _hash(image: np.ndarray) -> str:
    small = cv2.resize(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
        (8, 8),
    )

    mean = float(small.mean())

    bits = "".join(
        "1" if int(value) >= mean else "0"
        for value in small.flatten()
    )

    return f"{int(bits, 2):016x}"


class ClassroomOracle:
    def __init__(self, reference_path: Path):
        if not YUNET.is_file() or not SFACE.is_file():
            raise FileNotFoundError(
                "YuNet/SFace models are missing from image_checks/models."
            )

        self.detector = cv2.FaceDetectorYN.create(
            str(YUNET),
            "",
            (320, 320),
            0.8,
            0.3,
            5000,
        )

        self.recognizer = cv2.FaceRecognizerSF.create(
            str(SFACE),
            "",
        )

        reference = cv2.imread(str(reference_path))

        if reference is None:
            raise FileNotFoundError(
                f"Reference image not found/readable: {reference_path}"
            )

        self.reference_embedding = self._largest_face_embedding(reference)

    def _faces(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]

        self.detector.setInputSize(
            (width, height)
        )

        _, faces = self.detector.detect(image)

        if faces is None:
            return np.empty(
                (0, 15),
                dtype=np.float32,
            )

        return faces

    def _largest_face_embedding(
        self,
        image: np.ndarray,
    ) -> np.ndarray | None:
        faces = self._faces(image)

        if len(faces) == 0:
            return None

        largest_index = np.argmax(
            faces[:, 2] * faces[:, 3]
        )

        largest_face = faces[largest_index]

        aligned = self.recognizer.alignCrop(
            image,
            largest_face,
        )

        return self.recognizer.feature(aligned)

    def _best_face_similarity(
        self,
        image: np.ndarray,
    ) -> float | None:
        """Compare the reference with every detected face."""

        if self.reference_embedding is None:
            return None

        faces = self._faces(image)

        if len(faces) == 0:
            return None

        similarities: list[float] = []

        for face in faces:
            try:
                aligned = self.recognizer.alignCrop(
                    image,
                    face,
                )

                embedding = self.recognizer.feature(
                    aligned
                )

                similarity = self.recognizer.match(
                    self.reference_embedding,
                    embedding,
                    cv2.FaceRecognizerSF_FR_COSINE,
                )

                similarities.append(float(similarity))

            except cv2.error:
                continue

        if not similarities:
            return None

        return max(similarities)

    def _classroom_background_check(
        self,
        image: np.ndarray,
        test_id: str,
        face_count: int,
    ) -> tuple[str, float, bool]:
        """Perform a lightweight OpenCV scene-background check.

        E02 is expected to be an outdoor university-campus scene.
        E01 and E03-E07 are expected to be classroom scenes.

        This is a screening check. Manual review is still required for
        exact objects, actions, emotions, and continuity.
        """
        height, width = image.shape[:2]

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV,
        )

        edges = cv2.Canny(
            gray,
            70,
            160,
        )

        horizontal_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                max(15, width // 25),
                1,
            ),
        )

        horizontal_edges = cv2.morphologyEx(
            edges,
            cv2.MORPH_OPEN,
            horizontal_kernel,
        )

        horizontal_density = float(
            np.count_nonzero(horizontal_edges)
            / max(1, horizontal_edges.size)
        )

        bright_pixels = cv2.inRange(
            hsv,
            np.array([0, 0, 145]),
            np.array([180, 100, 255]),
        )

        bright_ratio = float(
            np.count_nonzero(bright_pixels)
            / max(1, bright_pixels.size)
        )

        green_pixels = cv2.inRange(
            hsv,
            np.array([30, 35, 25]),
            np.array([95, 255, 220]),
        )

        green_ratio = float(
            np.count_nonzero(green_pixels)
            / max(1, green_pixels.size)
        )

        if test_id == "E02":
            scene_type = "outdoor_campus"

            score = min(
                1.0,
                (green_ratio * 3.0)
                + (horizontal_density * 8.0),
            )

            return (
                scene_type,
                round(score, 4),
                score >= 0.08,
            )

        scene_type = "university_classroom"

        score = min(
            1.0,
            (bright_ratio * 0.65)
            + (horizontal_density * 8.0)
            + (min(face_count, 12) / 30.0),
        )

        return (
            scene_type,
            round(score, 4),
            score >= 0.20,
        )

    def _failed_result(
        self,
        test_id: str,
        path: Path,
        exists: bool,
        readable: bool,
    ) -> ClassroomResult:
        return ClassroomResult(
            test_id=test_id,
            path=str(path.relative_to(ROOT)),
            exists=exists,
            readable=readable,
            width=None,
            height=None,
            aspect_ratio=None,
            aspect_pass=False,
            face_count=None,
            main_face_similarity=None,
            similarity_pass=None,
            blur_score=None,
            duplicate_hash=None,
            scene_type="UNKNOWN",
            classroom_score=None,
            classroom_background_pass=None,
            objective_status="FAIL",
        )

    def evaluate(
        self,
        test_id: str,
        path: Path,
    ) -> ClassroomResult:
        if not path.exists():
            return self._failed_result(
                test_id,
                path,
                exists=False,
                readable=False,
            )

        image = cv2.imread(str(path))

        if image is None:
            return self._failed_result(
                test_id,
                path,
                exists=True,
                readable=False,
            )

        relative = str(path.relative_to(ROOT))

        height, width = image.shape[:2]

        ratio = (
            width / height
            if height
            else 0.0
        )

        faces = self._faces(image)
        face_count = int(len(faces))

        similarity = self._best_face_similarity(image)

        identity_required = test_id != "E01"

        similarity_pass = (
            similarity is not None
            and similarity >= SFACE_COSINE_THRESHOLD
        )

        (
            scene_type,
            classroom_score,
            classroom_background_pass,
        ) = self._classroom_background_check(
            image,
            test_id,
            face_count,
        )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

        blur = float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F,
            ).var()
        )

        aspect_pass = abs(ratio - 16 / 9) <= 0.08

        objective_pass = (
            aspect_pass
            and width >= 640
            and face_count >= 1
            and classroom_background_pass
            and (
                not identity_required
                or similarity_pass
            )
        )

        return ClassroomResult(
            test_id=test_id,
            path=relative,
            exists=True,
            readable=True,
            width=width,
            height=height,
            aspect_ratio=round(ratio, 6),
            aspect_pass=aspect_pass,
            face_count=face_count,
            main_face_similarity=(
                None
                if similarity is None
                else round(similarity, 6)
            ),
            similarity_pass=(
                None
                if not identity_required
                else bool(similarity_pass)
            ),
            blur_score=round(blur, 2),
            duplicate_hash=_hash(image),
            scene_type=scene_type,
            classroom_score=classroom_score,
            classroom_background_pass=(
                classroom_background_pass
            ),
            objective_status=(
                "PASS"
                if objective_pass
                else "FAIL"
            ),
        )


def load_manual_reviews(
    path: Path,
) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}

    with path.open(
        newline="",
        encoding="utf-8-sig",
    ) as file:
        return {
            row["test_id"]: row
            for row in csv.DictReader(file)
        }


def run_classroom_validation(
    root: Path = ROOT,
) -> dict:
    reference = (
        root
        / "evidence"
        / "images"
        / "classroom"
        / "student_reference.png"
    )

    output_dir = (
        root
        / "evidence"
        / "images"
        / "classroom"
    )

    oracle = ClassroomOracle(reference)

    manual = load_manual_reviews(
        root
        / "evidence"
        / "classroom_manual_reviews.csv"
    )

    results = []
    seen: dict[str, str] = {}

    for test_id in CASE_IDS:
        result = oracle.evaluate(
            test_id,
            output_dir / f"{test_id}.png",
        )

        if (
            result.duplicate_hash
            and result.duplicate_hash in seen
        ):
            result.objective_status = "FAIL"
            result.review_note = (
                f"Duplicate of {seen[result.duplicate_hash]}"
            )

        elif result.duplicate_hash:
            seen[result.duplicate_hash] = test_id

        review = manual.get(test_id, {})

        result.manual_feature_verdict = review.get(
            "manual_feature_verdict",
            "NOT_REVIEWED",
        )

        result.review_note = review.get(
            "review_note",
            result.review_note,
        )

        results.append(asdict(result))

    report = {
        "test_suite": "Member 2 classroom storyboard",
        "objective_pass": sum(
            result["objective_status"] == "PASS"
            for result in results
        ),
        "objective_fail": sum(
            result["objective_status"] == "FAIL"
            for result in results
        ),
        "reference_image": str(
            reference.relative_to(root)
        ),
        "identity_threshold": SFACE_COSINE_THRESHOLD,
        "scene_check": {
            "enabled": True,
            "method": "OpenCV heuristic screening",
            "note": (
                "Classroom background screening checks "
                "brightness, horizontal furniture-like "
                "edges, green outdoor content, and face "
                "count. Exact classroom objects and "
                "semantic actions still require manual review."
            ),
        },
        "limitation": (
            "SFace supports identity similarity; classroom "
            "action, emotion, clothing, mole, and continuity "
            "require manual review."
        ),
        "results": results,
    }

    report_path = (
        root
        / "evidence"
        / "classroom_validation_report.json"
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return report