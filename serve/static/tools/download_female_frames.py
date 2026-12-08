#!/usr/bin/env python3
"""Download PlixBi's existing female portrait frames for local-first loading."""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path


STATIC_ROOT = Path(__file__).resolve().parents[1]
ENGINE_PATH = STATIC_ROOT / "portrait-engine.js"
DEFAULT_OUTPUT = STATIC_ROOT / "assets" / "female"
CDN_PREFIX = (
    "https://images.higgs.ai/?default=1&output=webp&url="
    "https%3A%2F%2Fd8j0ntlcm91z4.cloudfront.net%2F"
    "user_38xzZboKViGWJOttwIXH07lWA1P%2Fhf_"
)


def frame_ids() -> dict[str, str]:
    source = ENGINE_PATH.read_text(encoding="utf-8")
    match = re.search(r"const IDS = (\{.*?\});", source, re.DOTALL)
    if not match:
        raise RuntimeError(f"Could not find the IDS map in {ENGINE_PATH}")
    result = json.loads(match.group(1))
    if not isinstance(result, dict) or not result:
        raise RuntimeError("The IDS map is empty or invalid")
    return result


def download(name: str, frame_id: str, output: Path, force: bool) -> str:
    destination = output / f"{name}.webp"
    if destination.exists() and not force:
        return "cached"

    url = f"{CDN_PREFIX}{frame_id}.png&w=768&q=82"
    request = urllib.request.Request(url, headers={"User-Agent": "PlixBi-frame-cache/1.0"})
    temporary = destination.with_suffix(".webp.part")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
            raise RuntimeError(f"{name}: server did not return a WebP image")
        temporary.write_bytes(data)
        temporary.replace(destination)
        return "downloaded"
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="replace frames already on disk")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    frames = frame_ids()
    downloaded = cached = failed = 0
    for index, (name, frame_id) in enumerate(frames.items(), 1):
        try:
            status = download(name, frame_id, output, args.force)
            downloaded += status == "downloaded"
            cached += status == "cached"
            print(f"[{index:02}/{len(frames)}] {name}: {status}")
        except (OSError, RuntimeError, urllib.error.URLError) as error:
            failed += 1
            print(f"[{index:02}/{len(frames)}] {name}: FAILED ({error})", file=sys.stderr)

    available = sorted(path.stem for path in output.glob("*.webp"))
    (output / "manifest.json").write_text(
        json.dumps({"frames": available}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Complete: {downloaded} downloaded, {cached} cached, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
