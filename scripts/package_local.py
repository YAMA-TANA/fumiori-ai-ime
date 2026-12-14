"""Build the local 2.8.0 runtime ZIP and SHA256SUMS.txt from staged assets."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

VERSION = "2.8.0"


def build_package(source_dir: Path, output_dir: Path) -> tuple[Path, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / f"Fumiori-{VERSION}-local.zip"
    fixed_files = [
        f"Start-Fumiori-{VERSION}.cmd",
        "check_280.py",
        "Switch-Mozc.ps1",
        f"RELEASE_NOTES_v{VERSION}.md",
        "BENCHMARK_280.md",
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY_LICENSES.md",
        "product_settings.py",
        "ai_ime_tray.py",
        "settings_ui.py",
        "onboarding_ui.py",
        "ai_ime_gui.py",
        "build/dual-encoder-v2-130m-int8.opt.onnx",
        "build/client.exe",
        "mozc/mozc_server.exe",
    ]
    candidates: list[Path] = [source_dir / rel for rel in fixed_files]
    for pattern in (
        "icon*.png",
        "ranker/*.py",
        "models/onnx/*",
        "models/gpt/*",
        "data/*.txt",
        "data/*.tsv",
        "data/massive_homophone_database.json",
    ):
        candidates.extend(source_dir.glob(pattern))

    files = sorted({p.resolve() for p in candidates if p.is_file()})
    root_resolved = source_dir.resolve()
    with ZipFile(out, "w", allowZip64=True) as zf:
        for file_path in files:
            rel = file_path.relative_to(root_resolved).as_posix()
            compress = ZIP_STORED if file_path.stat().st_size > 50_000_000 else ZIP_DEFLATED
            zf.write(file_path, f"Fumiori-{VERSION}/{rel}", compress_type=compress)

    with ZipFile(out, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Package CRC mismatch: {bad}")

    digest = hashlib.sha256()
    with out.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    sha256_hex = digest.hexdigest().upper()
    (output_dir / "SHA256SUMS.txt").write_text(
        f"{sha256_hex}  {out.name}\n", encoding="utf-8"
    )
    print(f"PACKAGED {len(files)} files -> {out} ({out.stat().st_size} bytes) SHA256={sha256_hex}")
    return out, sha256_hex


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"release/{VERSION}")
    build_package(src, dst)
