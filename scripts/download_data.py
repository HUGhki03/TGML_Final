"""Fetch the configured NWB recording and verify its SHA-256 digest."""

import argparse
import hashlib
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from tgml.config import load_config, project_root


def _verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"sha256 mismatch: expected {expected}, found {digest}")


def main() -> int:
    """Download only a missing recording. Return 1 on an integrity or I/O error."""
    data = load_config()["data"]
    configured_path = project_root() / data["nwb_path"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=configured_path.parent)
    path = parser.parse_args().out / configured_path.name
    try:
        if path.exists():
            _verify(path, data["sha256"])
            status = "exists"
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Publish only a complete, verified file, including on a retried download.
            with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
                with urlopen(data["url"], timeout=60) as response:
                    shutil.copyfileobj(response, tmp)
                tmp.close()
                verified = Path(tmp.name)
                _verify(verified, data["sha256"])
                # Leave the temporary name available for context-manager cleanup.
                try:
                    path.hardlink_to(verified)
                except FileExistsError:
                    _verify(path, data["sha256"])
            status = "downloaded"
    except (OSError, ValueError) as exc:
        print(f"{path}: {exc}", file=sys.stderr)
        return 1
    print(f"{path} {status}; sha256 matches {data['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
