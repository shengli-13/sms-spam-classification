"""Download DistilBERT files directly (no Hugging Face cache symlinks)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import requests

FILES = [
    "config.json",
    "tokenizer_config.json",
    "vocab.txt",
    "tokenizer.json",
    "model.safetensors",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--endpoint",
        default="https://hf-mirror.com",
        help="Hugging Face compatible endpoint",
    )
    parser.add_argument(
        "--repo", default="distilbert-base-uncased", help="Model repository id"
    )
    parser.add_argument(
        "--output",
        default="artifacts/hf_models/distilbert-base-uncased",
        help="Local output directory",
    )
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    base = f"{args.endpoint.rstrip('/')}/{args.repo}/resolve/main/"
    for filename in FILES:
        target = output / filename
        if target.exists() and target.stat().st_size > 0:
            print(f"exists {filename} ({target.stat().st_size:,} bytes)")
            continue
        url = base + filename
        print(f"GET {url}")
        started = time.time()
        response = requests.get(url, stream=True, timeout=120, allow_redirects=True)
        response.raise_for_status()
        temporary = target.with_suffix(target.suffix + ".part")
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
        temporary.replace(target)
        print(f"  {target.stat().st_size:,} bytes in {time.time() - started:.1f}s")
    print(f"ready: {output}")


if __name__ == "__main__":
    main()
