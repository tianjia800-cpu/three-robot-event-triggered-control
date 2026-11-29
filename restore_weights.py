"""Restore the frozen policy checkpoint distributed in three binary parts."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

WEIGHTS = Path(__file__).resolve().parent / "reference/baseline/source_data/networks.pt"
SHA256 = "457ac21cd024b0b6529e7587e198842d89b47707232bcaf6579f04be764d193b"


def restore_weights():
    if WEIGHTS.is_file():
        if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"Checkpoint checksum mismatch: {WEIGHTS}")
        return
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=WEIGHTS.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        with temporary.open("wb") as output:
            for index in range(1, 4):
                part = WEIGHTS.with_suffix(f".pt.part{index}").read_bytes()
                output.write(part)
                digest.update(part)
        if digest.hexdigest() != SHA256:
            raise ValueError("Checkpoint parts failed their combined SHA-256 check.")
        os.replace(temporary, WEIGHTS)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    restore_weights()
    print(f"Verified {WEIGHTS.name} ({SHA256})")
