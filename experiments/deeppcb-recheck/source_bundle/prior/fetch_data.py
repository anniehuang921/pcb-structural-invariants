"""Materialize the official DeepPCB sample and verify its Git blob identity."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

COMMIT = "08e98c4db5922613fb97176eb3d6497d48260cb1"
REPO = f"https://raw.githubusercontent.com/tangsanli5201/DeepPCB/{COMMIT}"


def git_blob_digest(contents):
    return hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()


def materialize(entry):
    expected, path = entry.split(maxsplit=1)
    destination = Path("data") / path
    if destination.is_file() and git_blob_digest(destination.read_bytes()) == expected:
        return
    with urlopen(f"{REPO}/{path}", timeout=45) as response:
        payload = response.read()
    if git_blob_digest(payload) != expected:
        raise ValueError(f"Unexpected Git blob identity for {path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)


if __name__ == "__main__":
    entries = Path("source_git_blob_sha1.txt").read_text().splitlines()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for _ in pool.map(materialize, entries):
            pass
    print(f"Verified {len(entries)} Git blobs.")
