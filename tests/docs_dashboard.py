"""Doc-site dashboard helpers for the FHT-Deans smoke tests."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
HTML_DIR = DOCS_DIR / "_build" / "html"
XML_DIR = DOCS_DIR / "_build" / "xml"
REFERENCE_DIR = DOCS_DIR / "reference"


def packet_pages() -> list[Path]:
    top = sorted(DOCS_DIR.glob("*.md")) + sorted(DOCS_DIR.glob("*.txt"))
    development = sorted((DOCS_DIR / "development").rglob("*.md"))
    reference = sorted(REFERENCE_DIR.glob("*.md")) + sorted(REFERENCE_DIR.glob("*.rst"))
    return top + development + reference
