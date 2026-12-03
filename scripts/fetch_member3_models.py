"""Download the pretrained models used by the Member 3 video oracle (one-off, ~2 GB).

    python scripts/fetch_member3_models.py

* YOLOv8n and the MediaPipe pose landmarker are committed under video_checks/models/;
  they are re-downloaded only if missing.
* YuNet / SFace are Member 2's committed files in image_checks/models/.
* CLIP ViT-B/16 and X-CLIP (base, patch32, Kinetics-400) go into .hf_cache/hub
  (git-ignored). Override the location with M3_HF_CACHE.

After this, every run works offline (the runner sets HF_HUB_OFFLINE=1).
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FILES = {
    ROOT / "video_checks" / "models" / "yolov8n.pt":
        "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt",
    ROOT / "video_checks" / "models" / "pose_landmarker_lite.task":
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
}


def main() -> None:
    for path, url in FILES.items():
        if path.is_file():
            print(f"ok      {path.relative_to(ROOT)}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"fetch   {url}")
        urllib.request.urlretrieve(url, path)
    for p in (ROOT / "image_checks" / "models").glob("*.onnx"):
        print(f"ok      {p.relative_to(ROOT)} (Member 2)")

    from huggingface_hub import snapshot_download
    from video_checks.semantic_validator import CLIP_ID, HF_CACHE, XCLIP_ID
    for repo in (CLIP_ID, XCLIP_ID):
        print(f"fetch   {repo} -> {HF_CACHE}")
        snapshot_download(repo, cache_dir=str(HF_CACHE), allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model"])
    print("done – runs can now be executed offline")


if __name__ == "__main__":
    main()
