"""Pixel oracle for the life-stage portraits.

Each check reads the image. The expected age band comes from the test case.
A case passes only when the measured band matches that request and none of
the major constraints fail: one face, warm medium-brown skin, an outdoor
background, a 16:9 frame, and no readable sign.

Age band uses hair color and facial texture:
  silver hair >= 0.35            -> elderly
  smooth texture and dark hair   -> young-adult
  otherwise                      -> middle-age

Same-person uses OpenCV SFace. The cosine threshold 0.363 is the value
published with the opencv_zoo SFace demo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(__file__).resolve().parent / "models"
YUNET = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE = MODEL_DIR / "face_recognition_sface_2021dec.onnx"

SFACE_COSINE_THRESHOLD = 0.363
ASPECT_16_9 = 16 / 9

CASES = (
    {
        "id": "LS-AGE-22",
        "path": "evidence/images/life-stage/LS-AGE-22.jpg",
        "expected_band": "young-adult",
        "rule": "young-adult age band, about 22",
    },
    {
        "id": "LS-AGE-45",
        "path": "evidence/images/life-stage/LS-AGE-45.jpg",
        "expected_band": "middle-age",
        "rule": "R06 middle age, about 45",
    },
    {
        "id": "LS-AGE-75",
        "path": "evidence/images/life-stage/LS-AGE-75.jpg",
        "expected_band": "elderly",
        "rule": "R07 elderly, about 75",
    },
)


def _quiet_opencv() -> None:
    logging = getattr(getattr(cv2, "utils", None), "logging", None)
    if logging is not None:
        logging.setLogLevel(logging.LOG_LEVEL_ERROR)


_quiet_opencv()


@dataclass
class Observation:
    source: str
    width: int
    height: int
    face_count: int
    face_score: float
    face_box: tuple[int, int, int, int] | None
    hair_silver: float
    hair_dark: float
    texture: float
    skin_l: float
    skin_a: float
    skin_b: float
    outdoor_green: float
    text_rows: int
    age_band: str | None
    embedding: np.ndarray | None = field(default=None, repr=False)

    @property
    def aspect(self) -> float:
        return self.width / self.height if self.height else 0.0


@dataclass
class Verdict:
    status: str
    reasons: list[str]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


class PortraitOracle:
    def __init__(self) -> None:
        if not YUNET.is_file() or not SFACE.is_file():
            raise FileNotFoundError(
                "Face models are missing from image_checks/models. "
                "YuNet and SFace ONNX files are required."
            )
        self._detector = cv2.FaceDetectorYN.create(
            str(YUNET), "", (320, 320), 0.8, 0.3, 5000
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(SFACE), "")

    def observe(self, source: str | Path | np.ndarray) -> Observation:
        if isinstance(source, np.ndarray):
            image = source
            label = "<array>"
        else:
            path = Path(source)
            if not path.is_file():
                path = ROOT / source
            image = cv2.imread(str(path))
            label = str(path)
            if image is None:
                raise FileNotFoundError(f"Could not read image: {path}")

        height, width = image.shape[:2]
        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(image)
        if faces is None or len(faces) == 0:
            return Observation(
                source=label,
                width=width,
                height=height,
                face_count=0,
                face_score=0.0,
                face_box=None,
                hair_silver=0.0,
                hair_dark=0.0,
                texture=0.0,
                skin_l=0.0,
                skin_a=0.0,
                skin_b=0.0,
                outdoor_green=self._outdoor_green(image, None),
                text_rows=self._text_rows(image, None),
                age_band=None,
                embedding=None,
            )

        order = np.argsort(-(faces[:, 2] * faces[:, 3]))
        face = faces[order[0]]
        box = tuple(int(v) for v in face[:4])
        silver, dark = self._hair(image, box)
        texture = self._texture(image, box)
        skin_l, skin_a, skin_b = self._skin(image, box)
        aligned = self._recognizer.alignCrop(image, face)
        embedding = self._recognizer.feature(aligned)
        return Observation(
            source=label,
            width=width,
            height=height,
            face_count=int(len(faces)),
            face_score=float(face[-1]),
            face_box=box,
            hair_silver=silver,
            hair_dark=dark,
            texture=texture,
            skin_l=skin_l,
            skin_a=skin_a,
            skin_b=skin_b,
            outdoor_green=self._outdoor_green(image, box),
            text_rows=self._text_rows(image, box),
            age_band=self.age_band(silver, dark, texture),
            embedding=embedding,
        )

    @staticmethod
    def age_band(silver: float, dark: float, texture: float) -> str:
        if silver >= 0.35:
            return "elderly"
        if texture < 260 and dark >= 0.25 and silver < 0.15:
            return "young-adult"
        return "middle-age"

    def same_person_score(self, left: Observation, right: Observation) -> float:
        if left.embedding is None or right.embedding is None:
            return 0.0
        return float(
            self._recognizer.match(
                left.embedding,
                right.embedding,
                cv2.FaceRecognizerSF_FR_COSINE,
            )
        )

    def verdict(self, obs: Observation, expected_band: str) -> Verdict:
        reasons: list[str] = []
        if obs.face_count != 1:
            reasons.append(f"face count is {obs.face_count}, expected 1")
        elif obs.face_score < 0.8:
            reasons.append(f"face score {obs.face_score:.3f} is below 0.8")
        if abs(obs.aspect - ASPECT_16_9) > 0.05:
            reasons.append(f"aspect {obs.aspect:.3f} is not 16:9")
        if obs.width < 640:
            reasons.append(f"width {obs.width} is below 640")
        if not self._warm_medium_brown(obs):
            reasons.append(
                f"skin Lab L={obs.skin_l:.1f} a={obs.skin_a:.1f} b={obs.skin_b:.1f} "
                "is outside warm medium-brown"
            )
        if obs.outdoor_green < 0.20:
            reasons.append(f"outdoor green fraction {obs.outdoor_green:.3f} is below 0.20")
        if obs.text_rows > 0:
            reasons.append(f"readable text rows: {obs.text_rows}")
        if obs.age_band != expected_band:
            reasons.append(f"age band is {obs.age_band}, expected {expected_band}")
        return Verdict("fail" if reasons else "pass", reasons)

    @staticmethod
    def _warm_medium_brown(obs: Observation) -> bool:
        return 130 <= obs.skin_l <= 190 and 136 <= obs.skin_a <= 155 and 142 <= obs.skin_b <= 165

    @staticmethod
    def _hair(image: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float]:
        height, width = image.shape[:2]
        x, y, fw, fh = box
        y1 = max(0, y - int(fh * 0.45))
        y2 = min(height, max(y1 + 1, y + int(fh * 0.05)))
        x1 = max(0, x + int(fw * 0.20))
        x2 = min(width, x + int(fw * 0.80))
        hair = image[y1:y2, x1:x2]
        if hair.size == 0:
            return 0.0, 0.0
        hsv = cv2.cvtColor(hair, cv2.COLOR_BGR2HSV)
        saturation, value = hsv[:, :, 1], hsv[:, :, 2]
        silver = float(((saturation < 55) & (value > 110)).mean())
        dark = float((value < 70).mean())
        return silver, dark

    @staticmethod
    def _texture(image: np.ndarray, box: tuple[int, int, int, int]) -> float:
        x, y, fw, fh = box
        height, width = image.shape[:2]
        x2, y2 = min(width, x + fw), min(height, y + fh)
        crop = image[max(0, y) : y2, max(0, x) : x2]
        if crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def _skin(image: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float, float]:
        height, width = image.shape[:2]
        x, y, fw, fh = box
        slices = (
            (y + int(fh * 0.18), y + int(fh * 0.32), x + int(fw * 0.35), x + int(fw * 0.65)),
            (y + int(fh * 0.48), y + int(fh * 0.72), x + int(fw * 0.12), x + int(fw * 0.32)),
            (y + int(fh * 0.48), y + int(fh * 0.72), x + int(fw * 0.68), x + int(fw * 0.88)),
        )
        parts = []
        for y1, y2, x1, x2 in slices:
            y1, y2 = max(0, y1), min(height, y2)
            x1, x2 = max(0, x1), min(width, x2)
            if y2 > y1 and x2 > x1:
                parts.append(image[y1:y2, x1:x2].reshape(-1, 3))
        if not parts:
            return 0.0, 0.0, 0.0
        pixels = np.concatenate(parts, axis=0)
        lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
        mean = lab.mean(axis=0)
        return float(mean[0]), float(mean[1]), float(mean[2])

    @staticmethod
    def _outdoor_green(image: np.ndarray, box: tuple[int, int, int, int] | None) -> float:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        green = (hsv[:, :, 0] > 35) & (hsv[:, :, 0] < 95) & (hsv[:, :, 1] > 30)
        if box is None:
            return float(green.mean())
        height, width = green.shape
        x, y, fw, fh = box
        mask = np.ones((height, width), dtype=bool)
        mask[max(0, y - 10) : min(height, y + fh + 10), max(0, x - 10) : min(width, x + fw + 10)] = False
        return float((green & mask).mean())

    @staticmethod
    def _text_rows(image: np.ndarray, box: tuple[int, int, int, int] | None) -> int:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        found = 0
        for y in range(4, height - 4, 4):
            row = gray[y].astype(np.int16)
            if box is not None:
                x, fy, fw, fh = box
                if fy - 40 <= y <= fy + int(fh * 2.5):
                    spans = ((0, max(0, x - 15)), (min(width, x + fw + 15), width))
                else:
                    spans = ((0, width),)
            else:
                spans = ((0, width),)
            for start, end in spans:
                span = row[start:end]
                if span.size < 100 or float(span.std()) < 70:
                    continue
                dark = span < (np.median(span) - 20)
                fraction = float(dark.mean())
                if not 0.04 <= fraction <= 0.55:
                    continue
                changes = int(np.count_nonzero(dark[1:] != dark[:-1]))
                if changes >= 12:
                    found += 1
        return found
