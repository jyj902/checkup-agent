"""macOS Vision OCR 기준선. `tools/vision_ocr.swift` 를 처음 쓸 때 컴파일해 둔다 (macOS 전용)."""

import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SWIFT_SRC = ROOT / "tools" / "vision_ocr.swift"
BINARY = ROOT / ".cache" / "vision_ocr"


def _ensure_binary() -> Path:
    if BINARY.exists() and BINARY.stat().st_mtime >= SWIFT_SRC.stat().st_mtime:
        return BINARY
    if shutil.which("swiftc") is None:
        raise RuntimeError("OCR 기준선은 macOS(swiftc)가 필요합니다")
    BINARY.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["swiftc", "-O", str(SWIFT_SRC), "-o", str(BINARY)],
        check=True,
        capture_output=True,
        timeout=300,
    )
    return BINARY


def run_ocr(image: Path) -> tuple[str, float]:
    """이미지 글자를 줄 단위 텍스트로. (텍스트, 걸린 초)"""
    exe = _ensure_binary()
    start = time.perf_counter()
    out = subprocess.run([str(exe), str(image)], check=True, capture_output=True, timeout=120)
    return out.stdout.decode("utf-8"), round(time.perf_counter() - start, 2)
