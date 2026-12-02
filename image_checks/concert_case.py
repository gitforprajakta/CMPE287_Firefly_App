"""TC-SU-01: outdoor concert photograph at Stanford.

The life-stage portrait checker expects one garden close-up, so it cannot
score this scene. This case measures the wide shot instead: a dominant
performer in the upper center, a blue-purple stage wall, a dense field of
phone lights, and warm sandstone at the left edge.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from image_checks.oracle import ROOT, PortraitOracle

CASE_ID = "TC-SU-01"
IMAGE = ROOT / "evidence/images/concert/TC-SU-01.jpg"

# Items confirmed by looking at the photograph. They are not pixel thresholds.
VISUAL_REVIEW = (
    {"item": "Performer center stage, singing into a handheld microphone", "result": "pass"},
    {"item": "Other hand raised toward the crowd", "result": "pass"},
    {"item": "Long blonde wavy hair, open mouth, red lipstick", "result": "pass"},
    {"item": "Midnight-blue sequin outfit and glitter knee-high boots", "result": "pass"},
    {"item": "LED wall of blue, silver, and purple waves, with speakers and trusses", "result": "pass"},
    {"item": "Sandstone arches, red-tile roofs, and a palm tree around the stage", "result": "pass"},
    {"item": "Sunset on the left and deep blue sky on the right", "result": "pass"},
    {"item": "Dense crowd with phones and glowing wristbands", "result": "pass"},
    {"item": "No caption, logo, or watermark", "result": "pass"},
    {"item": "Friendship bracelets and readable crowd signs are not distinguishable", "result": "minor"},
)


@dataclass
class ConcertMeasurement:
    width: int
    height: int
    face_count: int
    main_score: float
    main_center_x: float
    main_top_y: float
    main_area: int
    second_area: int
    lower_faces: int
    light_hair: float
    stage_blue: float
    crowd_lights: int
    building_red_lead: float

    @property
    def aspect(self) -> float:
        return self.width / self.height if self.height else 0.0


def measure(path: str | Path, oracle: PortraitOracle | None = None) -> ConcertMeasurement:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    height, width = image.shape[:2]
    detector = (oracle or PortraitOracle())._detector
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    if faces is None or len(faces) == 0:
        return ConcertMeasurement(
            width, height, 0, 0.0, 0.0, 0.0, 0, 0, 0, 0.0, _stage_blue(image), _crowd_lights(image), _building_red_lead(image)
        )

    areas = faces[:, 2] * faces[:, 3]
    order = np.argsort(-areas)
    main = faces[order[0]]
    x, y, fw, fh = [int(v) for v in main[:4]]
    lower = 0
    for face in faces[order[1:]]:
        if face[1] > height * 0.45:
            lower += 1
    second = int(areas[order[1]]) if len(order) > 1 else 0
    return ConcertMeasurement(
        width=width,
        height=height,
        face_count=int(len(faces)),
        main_score=float(main[-1]),
        main_center_x=(x + fw / 2) / width,
        main_top_y=y / height,
        main_area=int(areas[order[0]]),
        second_area=second,
        lower_faces=lower,
        light_hair=_light_hair(image, (x, y, fw, fh)),
        stage_blue=_stage_blue(image),
        crowd_lights=_crowd_lights(image),
        building_red_lead=_building_red_lead(image),
    )


def reasons(obs: ConcertMeasurement) -> list[str]:
    found: list[str] = []
    if abs(obs.aspect - (16 / 9)) > 0.05:
        found.append(f"aspect {obs.aspect:.3f} is not 16:9")
    if obs.width < 1000:
        found.append(f"width {obs.width} is below 1000")
    if obs.main_score < 0.85:
        found.append(f"main face score {obs.main_score:.3f} is below 0.85")
    if not 0.35 <= obs.main_center_x <= 0.70:
        found.append(f"main face is not in the center (x={obs.main_center_x:.2f})")
    if obs.main_top_y > 0.35:
        found.append(f"main face is too low for a foreground performer (y={obs.main_top_y:.2f})")
    if obs.second_area and obs.main_area < obs.second_area * 2:
        found.append("main face is not clearly larger than the crowd faces")
    if obs.lower_faces < 3:
        found.append(f"only {obs.lower_faces} faces in the crowd band")
    if obs.light_hair < 0.10:
        found.append(f"light hair fraction {obs.light_hair:.3f} is below 0.10")
    if obs.stage_blue < 0.25:
        found.append(f"stage blue-purple fraction {obs.stage_blue:.3f} is below 0.25")
    if obs.crowd_lights < 500:
        found.append(f"crowd light count {obs.crowd_lights} is below 500")
    if obs.building_red_lead < 15:
        found.append(f"left building red lead {obs.building_red_lead:.1f} is below 15")
    return found


def _light_hair(image: np.ndarray, box: tuple[int, int, int, int]) -> float:
    height, width = image.shape[:2]
    x, y, fw, fh = box
    y1 = max(0, y - int(fh * 0.8))
    y2 = max(y1 + 1, y + int(fh * 0.1))
    hair = image[y1:y2, max(0, x) : min(width, x + fw)]
    if hair.size == 0:
        return 0.0
    hsv = cv2.cvtColor(hair, cv2.COLOR_BGR2HSV)
    hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    blonde = ((hue < 30) | (hue > 160)) & (saturation < 120) & (value > 120)
    return float(blonde.mean())


def _stage_blue(image: np.ndarray) -> float:
    height, width = image.shape[:2]
    window = image[int(height * 0.12) : int(height * 0.58), int(width * 0.18) : int(width * 0.86)]
    hsv = cv2.cvtColor(window, cv2.COLOR_BGR2HSV)
    hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    blue = (hue > 95) & (hue < 145) & (saturation > 40) & (value > 40)
    return float(blue.mean())


def _crowd_lights(image: np.ndarray) -> int:
    height = image.shape[0]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    band = hsv[int(height * 0.55) : int(height * 0.80)]
    lights = (band[:, :, 2] > 200) & (band[:, :, 1] < 90)
    return int(lights.sum())


def _building_red_lead(image: np.ndarray) -> float:
    height, width = image.shape[:2]
    building = image[int(height * 0.22) : int(height * 0.48), : int(width * 0.16)]
    mean = building.mean(axis=(0, 1))
    return float(mean[2] - mean[0])


def report(path: str | Path | None = None) -> dict:
    obs = measure(IMAGE)
    failed = reasons(obs)
    payload = {
        "id": CASE_ID,
        "scenario": "Taylor Swift outdoor concert at Stanford University",
        "image": str(IMAGE.relative_to(ROOT)),
        "automated_status": "fail" if failed else "pass",
        "automated_reasons": failed,
        "measurements": {
            "width": obs.width,
            "height": obs.height,
            "aspect": round(obs.aspect, 3),
            "face_count": obs.face_count,
            "main_face_score": round(obs.main_score, 3),
            "main_face_center_x": round(obs.main_center_x, 3),
            "main_face_top_y": round(obs.main_top_y, 3),
            "main_face_area": obs.main_area,
            "second_face_area": obs.second_area,
            "lower_crowd_faces": obs.lower_faces,
            "light_hair": round(obs.light_hair, 3),
            "stage_blue": round(obs.stage_blue, 3),
            "crowd_lights": obs.crowd_lights,
            "building_red_lead": round(obs.building_red_lead, 1),
        },
        "visual_review": list(VISUAL_REVIEW),
    }
    if path is not None:
        Path(path).write_text(json.dumps(payload, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    out = ROOT / "evidence" / "concert_validation_report.json"
    result = report(out)
    print(f"{result['id']} automated {result['automated_status'].upper()}")
    for key, value in result["measurements"].items():
        print(f"  {key}: {value}")
    if result["automated_reasons"]:
        for reason in result["automated_reasons"]:
            print(f"  - {reason}")
    print(f"Report: {out}")
