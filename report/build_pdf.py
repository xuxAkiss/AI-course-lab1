"""Render HTML report to PDF via headless Edge/Chrome and verify <= 8-page limit with PyMuPDF."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf


BROWSER_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]


def find_browser() -> Path:
    for p in BROWSER_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("Neither Microsoft Edge nor Google Chrome was found for PDF rendering.")


def build_pdf(html_path: Path, pdf_path: Path, max_pages: int = 8, render_preview_dir: Path | None = None) -> int:
    browser = find_browser()
    html_abs = html_path.resolve()
    pdf_abs = pdf_path.resolve()
    pdf_abs.parent.mkdir(parents=True, exist_ok=True)

    tmp_profile = Path(tempfile.mkdtemp(prefix="lab5_pdf_profile_"))
    try:
        cmd = [
            str(browser),
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-extensions",
            "--disable-crash-reporter",
            f"--user-data-dir={tmp_profile}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_abs}",
            html_abs.as_uri(),
        ]
        subprocess.run(cmd, check=True, timeout=45)
    finally:
        shutil.rmtree(tmp_profile, ignore_errors=True)

    doc = pymupdf.open(pdf_abs)
    n_pages = len(doc)
    print(f"Rendered PDF: {pdf_abs} ({n_pages} pages)")
    if render_preview_dir is not None:
        render_preview_dir.mkdir(parents=True, exist_ok=True)
        for old in render_preview_dir.glob("page_*.png"):
            old.unlink()
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=150)
            pix.save(render_preview_dir / f"page_{i}.png")
    doc.close()

    if n_pages > max_pages:
        print(f"[WARNING] PDF has {n_pages} pages, exceeding the strict {max_pages}-page limit!")
    else:
        print(f"[PASS] Page count ({n_pages}) is within the <= {max_pages}-page requirement.")
    return n_pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile HTML report into <=8-page PDF.")
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--max-pages", type=int, default=8)
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args()
    n = build_pdf(args.html, args.pdf, max_pages=args.max_pages, render_preview_dir=args.preview_dir)
    sys.exit(0 if n <= args.max_pages else 1)


if __name__ == "__main__":
    main()
