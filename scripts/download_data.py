"""Download and verify the official UCI SMS Spam Collection archive."""
from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import DATASET_URL, RAW_DIR, RAW_ZIP, RAW_ZIP_SHA256  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_ZIP.exists():
        print(f"Downloading {DATASET_URL}")
        urllib.request.urlretrieve(DATASET_URL, RAW_ZIP)
    actual = sha256(RAW_ZIP)
    if actual.lower() != RAW_ZIP_SHA256.lower():
        raise RuntimeError(f"Checksum mismatch: {actual} != {RAW_ZIP_SHA256}")
    with zipfile.ZipFile(RAW_ZIP) as archive:
        names = archive.namelist()
        if "SMSSpamCollection" not in names:
            raise RuntimeError(f"Unexpected archive contents: {names}")
        archive.extractall(RAW_DIR)
        print("Extracted:", ", ".join(names))
    print(f"SHA256 verified: {actual}")


if __name__ == "__main__":
    main()
