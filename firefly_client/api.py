"""Adobe Firefly Generate Images API client.

Requires Firefly Services credentials from Adobe Developer Console:
  https://developer.adobe.com/console

Env vars:
  FIREFLY_SERVICES_CLIENT_ID
  FIREFLY_SERVICES_CLIENT_SECRET

Optional: load from a local .env file in the project root.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "evidence" / "images" / "generated"

TOKEN_URL = "https://ims-na1.adobelogin.com/ims/token/v3"
GENERATE_URL = "https://firefly-api.adobe.io/v3/images/generate"
GENERATE_ASYNC_URL = "https://firefly-api.adobe.io/v3/images/generate-async"

SCOPES = (
    "openid,AdobeID,session,additional_info,read_organizations,firefly_api,ff_apis"
)


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def credentials() -> tuple[str, str]:
    _load_dotenv()
    client_id = os.environ.get("FIREFLY_SERVICES_CLIENT_ID", "").strip()
    client_secret = os.environ.get("FIREFLY_SERVICES_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise RuntimeError(
            "Missing Firefly API credentials.\n"
            "Set FIREFLY_SERVICES_CLIENT_ID and FIREFLY_SERVICES_CLIENT_SECRET\n"
            "in the environment or in a .env file at the project root.\n"
            "Get them from: https://developer.adobe.com/console "
            "(add Firefly Services API to a project).\n"
            "Note: a normal firefly.adobe.com login is NOT enough — you need "
            "Developer Console Client ID + Secret."
        )
    return client_id, client_secret


def _request(
    url: str,
    *,
    method: str = "GET",
    headers: dict | None = None,
    data: bytes | None = None,
    timeout: int = 180,
) -> tuple[int, dict | bytes]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            ctype = resp.headers.get("Content-Type", "")
            if "application/json" in ctype:
                return resp.status, json.loads(body.decode() or "{}")
            return resp.status, body
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode(errors="replace")
        try:
            payload = json.loads(err_body)
        except json.JSONDecodeError:
            payload = {"raw": err_body[:2000]}
        raise RuntimeError(f"HTTP {exc.code} from {url}: {payload}") from exc


def access_token(client_id: str, client_secret: str) -> str:
    form = urllib.parse.urlencode(
        {
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
            "scope": SCOPES,
        }
    ).encode()
    _, payload = _request(
        TOKEN_URL,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data=form,
        timeout=60,
    )
    assert isinstance(payload, dict)
    token = payload.get("access_token")
    if not token:
        raise RuntimeError(f"No access_token in IMS response: {payload}")
    return str(token)


@dataclass
class GeneratedImage:
    path: Path
    prompt: str
    seed: int | None
    width: int | None
    height: int | None
    raw: dict


def _download(url: str, dest: Path) -> None:
    status, body = _request(url, timeout=180)
    if isinstance(body, dict):
        raise RuntimeError(f"Expected image bytes, got JSON: {body}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)


def _outputs_from_response(payload: dict) -> list[dict]:
    outputs = payload.get("outputs") or payload.get("result", {}).get("outputs") or []
    if not outputs:
        raise RuntimeError(f"No outputs in Firefly response: {json.dumps(payload)[:1500]}")
    return outputs


def _poll_async(status_url: str, headers: dict, timeout_sec: int = 180) -> dict:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        _, payload = _request(status_url, headers=headers, timeout=60)
        assert isinstance(payload, dict)
        status = str(payload.get("status") or payload.get("jobStatus") or "").lower()
        if status in {"succeeded", "success", "complete", "completed", "done"}:
            return payload
        if status in {"failed", "error", "cancelled", "canceled"}:
            raise RuntimeError(f"Firefly async job failed: {payload}")
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for Firefly job: {status_url}")


def generate_images(
    prompt: str,
    *,
    out_dir: Path | None = None,
    stem: str = "firefly",
    num_variations: int = 1,
    width: int = 2048,
    height: int = 1152,
    content_class: str = "photo",
    use_async: bool = True,
) -> list[GeneratedImage]:
    """Send a prompt to Firefly and save generated image(s) under evidence/images/generated."""
    client_id, client_secret = credentials()
    token = access_token(client_id, client_secret)
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "x-api-key": client_id,
        "Authorization": f"Bearer {token}",
    }
    body = {
        "prompt": prompt,
        "numVariations": max(1, min(num_variations, 4)),
        "size": {"width": width, "height": height},
        "contentClass": content_class,
    }
    url = GENERATE_ASYNC_URL if use_async else GENERATE_URL
    _, payload = _request(
        url,
        method="POST",
        headers=headers,
        data=json.dumps(body).encode(),
        timeout=180,
    )
    assert isinstance(payload, dict)

    if use_async:
        status_url = (
            payload.get("statusUrl")
            or payload.get("links", {}).get("result", {}).get("href")
            or payload.get("job", {}).get("statusUrl")
        )
        if not status_url:
            # Some responses already include outputs.
            if not (payload.get("outputs") or payload.get("result")):
                raise RuntimeError(
                    f"Async submit succeeded but no statusUrl/outputs: {json.dumps(payload)[:1500]}"
                )
        else:
            payload = _poll_async(str(status_url), headers)

    outputs = _outputs_from_response(payload)
    dest_dir = out_dir or DEFAULT_OUT_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    results: list[GeneratedImage] = []

    for index, item in enumerate(outputs, start=1):
        image = item.get("image") or item
        image_url = (
            image.get("presignedUrl")
            or image.get("url")
            or (image.get("destination") or {}).get("url")
        )
        if not image_url:
            raise RuntimeError(f"Output missing image URL: {item}")
        path = dest_dir / f"{stem}-{stamp}-{index}.jpg"
        _download(str(image_url), path)
        size = image.get("size") or {}
        results.append(
            GeneratedImage(
                path=path,
                prompt=prompt,
                seed=item.get("seed"),
                width=size.get("width"),
                height=size.get("height"),
                raw=item,
            )
        )
    return results
