#!/usr/bin/env python3
"""Assemble DRScreen_JMBE_Final_Submission_Package.zip cleanly and securely.

Includes all Section 10 deliverables while strictly excluding credentials, API keys,
identifiable patient data, dependency caches, and raw temporary datasets.
"""

import hashlib
import json
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_ZIP = REPO_ROOT / "DRScreen_JMBE_Final_Submission_Package.zip"

EXCLUDE_SUBSTRINGS = {
    "creds.txt",
    ".env",
    ".git",
    "node_modules",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "playwright-report",
    "test-results",
    ".DS_Store",
}

EXCLUDE_EXTS = {".db", ".sqlite", ".sqlite3", ".log", ".aux", ".bbl", ".blg", ".out", ".toc"}


def is_safe_file(rel: Path) -> bool:
    parts = set(rel.parts)
    if parts & EXCLUDE_SUBSTRINGS:
        return False
    name = rel.name
    if name in {"creds.txt", ".env"} or (name.startswith(".env.") and name != ".env.example"):
        return False
    if rel.suffix.lower() in EXCLUDE_EXTS:
        # Keep audit logs / markdown / csv / json only; exclude LaTeX build junk
        if rel.parent.name == "paper" or rel.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
            return False
    return True


def collect_files() -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    seen_arc = set()

    def add_path(src: Path, arc_prefix: str) -> None:
        if not src.exists():
            return
        if src.is_file():
            rel = src.relative_to(REPO_ROOT)
            if not is_safe_file(rel):
                return
            arc = f"{arc_prefix}/{src.name}" if arc_prefix else src.name
            if arc not in seen_arc:
                seen_arc.add(arc)
                items.append((src, arc))
        else:
            for p in sorted(src.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(REPO_ROOT)
                    if not is_safe_file(rel):
                        continue
                    arc_rel = p.relative_to(src).as_posix()
                    arc = f"{arc_prefix}/{arc_rel}" if arc_prefix else arc_rel
                    if arc not in seen_arc:
                        seen_arc.add(arc)
                        items.append((p, arc))

    # 1. Latest manuscript PDF + separate Title Page + complete paper/ LaTeX source tree + bib + figures
    add_path(REPO_ROOT / "paper" / "main.pdf", "manuscript")
    add_path(REPO_ROOT / "paper" / "title_page.pdf", "manuscript")
    add_path(REPO_ROOT / "paper", "paper")

    # 2. Complete paper_package/jmbe_submission/ directory
    add_path(REPO_ROOT / "paper_package" / "jmbe_submission", "paper_package/jmbe_submission")

    # 3. Raw APTOS predictions & splits + IDRiD fixed predictions recovered from Drive zip
    add_path(REPO_ROOT / "paper_package" / "fold0_release", "raw_predictions_and_splits/fold0_release")
    idrid_fixed = Path("/tmp/idrid_fixed/results_idrid_fixed/predictions")
    if idrid_fixed.exists():
        for p in sorted(idrid_fixed.glob("*.csv")):
            arc = f"raw_predictions_and_splits/idrid_fixed_predictions/{p.name}"
            if arc not in seen_arc:
                seen_arc.add(arc)
                items.append((p, arc))

    # 4. Analysis, training & benchmarking code (ml/src, ml/*.py, ml/scripts, pwa/src, backend/app)
    for sub in ("ml/src", "ml/scripts", "ml/tests", "backend/app", "backend/tests", "pwa/src"):
        add_path(REPO_ROOT / sub, f"source_code/{sub}")
    for root_file in (
        "ml/train_teacher.py",
        "ml/train_distill.py",
        "ml/evaluate_ieee.py",
        "ml/export_onnx.py",
        "ml/requirements.txt",
        "backend/requirements.txt",
        "backend/pyproject.toml",
        "pwa/package.json",
        "pwa/package-lock.json",
        "pwa/vite.config.ts",
    ):
        p = REPO_ROOT / root_file
        if p.exists():
            arc = f"source_code/{root_file}"
            if arc not in seen_arc:
                seen_arc.add(arc)
                items.append((p, arc))

    return items


def main() -> None:
    items = collect_files()
    manifest = []
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in items:
            zf.write(src, arc)
            sha = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
            manifest.append({"archive_path": arc, "bytes": src.stat().st_size, "sha256_prefix": sha})
    manifest_path = REPO_ROOT / "paper_package" / "jmbe_submission" / "submission_zip_manifest.json"
    manifest_path.write_text(json.dumps({"zip": OUT_ZIP.name, "n_files": len(manifest), "total_uncompressed_bytes": sum(m["bytes"] for m in manifest), "files": manifest}, indent=2))
    print(f"Created {OUT_ZIP} ({OUT_ZIP.stat().st_size / (1024*1024):.2f} MiB, {len(items)} files).")


if __name__ == "__main__":
    main()
