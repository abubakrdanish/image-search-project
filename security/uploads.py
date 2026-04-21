"""
Upload security helper implementing a simple state machine.
"""

import os
from pathlib import Path
from typing import Protocol

STATUS_QUARANTINED = "QUARANTINED"
STATUS_CLEAN = "CLEAN"
STATUS_REJECTED = "REJECTED"


class Scanner(Protocol):
    def scan(self, path: Path) -> str:
        ...


class MockScanner:
    def scan(self, path: Path) -> str:
        # Always clean for offline testing
        return STATUS_CLEAN


class UploadManager:
    def __init__(self, quarantine_dir: Path, clean_dir: Path, scanner: Scanner | None = None):
        self.quarantine_dir = quarantine_dir
        self.clean_dir = clean_dir
        self.scanner = scanner or MockScanner()
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        self.clean_dir.mkdir(parents=True, exist_ok=True)

    def quarantine(self, filename: str, content: bytes) -> Path:
        target = self.quarantine_dir / filename
        target.write_bytes(content)
        return target

    def promote_if_clean(self, path: Path) -> tuple[str, Path | None]:
        verdict = self.scanner.scan(path)
        if verdict != STATUS_CLEAN:
            return STATUS_REJECTED, None
        dest = self.clean_dir / path.name
        dest.write_bytes(path.read_bytes())
        return STATUS_CLEAN, dest

    def can_serve(self, path: Path) -> bool:
        return path.resolve().is_file() and self.clean_dir in path.resolve().parents


def load_from_env() -> UploadManager:
    quarantine = Path(os.getenv("UPLOAD_QUARANTINE_DIR", "data/uploads/quarantine"))
    clean = Path(os.getenv("UPLOAD_CLEAN_DIR", "data/uploads/clean"))
    return UploadManager(quarantine, clean, MockScanner())
