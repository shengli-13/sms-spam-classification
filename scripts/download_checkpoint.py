"""Download the fine-tuned DistilBERT checkpoint from the GitHub release."""
from __future__ import annotations

import time
from pathlib import Path

import requests

URL = (
    "https://github.com/shengli-13/sms-spam-classification/"
    "releases/download/v1.0-model/distilbert_seed42.pt"
)
TARGET = Path("artifacts/checkpoints/distilbert_seed42.pt")


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists() and TARGET.stat().st_size > 1_000_000:
        print(f"exists: {TARGET} ({TARGET.stat().st_size:,} bytes)")
        return
    print(f"GET {URL}")
    started = time.time()
    response = requests.get(URL, stream=True, timeout=120, allow_redirects=True)
    response.raise_for_status()
    temporary = TARGET.with_suffix(TARGET.suffix + ".part")
    with temporary.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)
    temporary.replace(TARGET)
    print(f"downloaded {TARGET.stat().st_size:,} bytes in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
