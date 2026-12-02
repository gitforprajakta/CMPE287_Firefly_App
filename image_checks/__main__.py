"""Run the life-stage portrait checks and write a JSON report."""

import json
from pathlib import Path

from image_checks.oracle import CASES, ROOT, SFACE_COSINE_THRESHOLD, PortraitOracle


def main() -> int:
    oracle = PortraitOracle()
    observations = []
    case_rows = []
    for case in CASES:
        obs = oracle.observe(ROOT / case["path"])
        verdict = oracle.verdict(obs, case["expected_band"])
        observations.append(obs)
        case_rows.append(
            {
                "id": case["id"],
                "rule": case["rule"],
                "expected_band": case["expected_band"],
                "measured_band": obs.age_band,
                "status": verdict.status,
                "reasons": verdict.reasons,
                "face_count": obs.face_count,
                "face_score": round(obs.face_score, 3),
                "hair_silver": round(obs.hair_silver, 3),
                "hair_dark": round(obs.hair_dark, 3),
                "texture": round(obs.texture, 1),
                "skin_lab": [round(obs.skin_l, 1), round(obs.skin_a, 1), round(obs.skin_b, 1)],
                "outdoor_green": round(obs.outdoor_green, 3),
                "text_rows": obs.text_rows,
                "width": obs.width,
                "height": obs.height,
            }
        )

    pairs = []
    for i, left in enumerate(observations):
        for right_case, right in zip(CASES[i + 1 :], observations[i + 1 :]):
            score = oracle.same_person_score(left, right)
            pairs.append(
                {
                    "left": CASES[i]["id"],
                    "right": right_case["id"],
                    "cosine": round(score, 3),
                    "threshold": SFACE_COSINE_THRESHOLD,
                    "same_person": score >= SFACE_COSINE_THRESHOLD,
                }
            )

    passed = sum(row["status"] == "pass" for row in case_rows)
    report = {
        "oracle": (
            "YuNet face, hair and texture age band, warm-skin Lab range, "
            "outdoor green fraction, readable-text rows, SFace cosine"
        ),
        "cases": case_rows,
        "identity": pairs,
        "summary": {
            "passed": passed,
            "failed": len(case_rows) - passed,
            "same_person_pairs": sum(pair["same_person"] for pair in pairs),
            "identity_pairs": len(pairs),
        },
    }
    out = ROOT / "evidence" / "image_validation_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n")

    print("Life-stage portrait validation")
    for row in case_rows:
        print(
            f"{row['id']:12} expected {row['expected_band']:12} "
            f"measured {str(row['measured_band']):12} {row['status'].upper()}"
        )
        if row["reasons"]:
            for reason in row["reasons"]:
                print(f"             - {reason}")
    print("Same person (SFace cosine, threshold 0.363)")
    for pair in pairs:
        label = "same" if pair["same_person"] else "different"
        print(f"  {pair['left']} vs {pair['right']}: {pair['cosine']:.3f} {label}")
    print(
        f"{report['summary']['passed']}/{len(case_rows)} age cases passed. "
        f"Report: {out}"
    )
    return 0 if passed == len(case_rows) and all(pair["same_person"] for pair in pairs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
