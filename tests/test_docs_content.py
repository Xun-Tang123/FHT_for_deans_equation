"""Doc-site smoke tests for the FHT-Deans packet."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from .docs_dashboard import DOCS_DIR, HTML_DIR, REFERENCE_DIR, XML_DIR, packet_pages

pytestmark = [pytest.mark.smoke]


def _extract_doc_links(text: str) -> list[tuple[str, str]]:
    return re.findall(r"\[([^\]]+)\]\(([^)]+\.(?:md|txt|rst))\)", text)


def _normalize_doc_target(target: str) -> str:
    if target.endswith((".md", ".txt", ".rst")):
        return target.rsplit(".", 1)[0]
    return target


def _extract_toctree_blocks(text: str) -> list[tuple[str | None, list[str]]]:
    blocks: list[tuple[str | None, list[str]]] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() != "```{toctree}":
            i += 1
            continue
        caption: str | None = None
        entries: list[str] = []
        i += 1
        while i < len(lines) and lines[i].strip() != "```":
            line = lines[i].strip()
            if line.startswith(":caption:"):
                caption = line.split(":", 2)[2].strip()
            elif line and not line.startswith(":"):
                entries.append(line)
            i += 1
        blocks.append((caption, entries))
        i += 1
    return blocks


def _extract_section_targets(text: str, start_heading: str) -> list[str]:
    lines = text.splitlines()
    start_idx = None
    start_level = None
    for i, line in enumerate(lines):
        if line.strip() == start_heading:
            start_idx = i + 1
            start_level = len(start_heading.split(" ", 1)[0])
            break
    if start_idx is None or start_level is None:
        raise AssertionError(f"Missing section heading: {start_heading}")
    end_idx = len(lines)
    for i in range(start_idx, len(lines)):
        stripped = lines[i].strip()
        match = re.match(r"^(#{1,6})\s+\S", stripped)
        if match and len(match.group(1)) <= start_level:
            end_idx = i
            break
    section = "\n".join(lines[start_idx:end_idx])
    return [_normalize_doc_target(target) for _, target in _extract_doc_links(section)]


def _get_toctree_entries(text: str, caption: str) -> list[str]:
    for block_caption, entries in _extract_toctree_blocks(text):
        if block_caption == caption:
            return entries
    raise AssertionError(f"Missing toctree caption: {caption}")


def _extract_heading_levels(text: str) -> list[int]:
    levels: list[int] = []
    in_fence = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = re.match(r"^(#{1,6})\s+\S", stripped)
        if match:
            levels.append(len(match.group(1)))
    return levels


class TestBuildArtifacts:
    def test_key_html_pages_exist(self):
        for rel in [
            "index.html",
            "about.html",
            "architecture.html",
            "binary-tree-model.html",
            "getting-started.html",
            "testing.html",
            "llms.html",
            "reference/index.html",
            "reference/source-tree.html",
            "reference/python-api.html",
        ]:
            assert (HTML_DIR / rel).exists(), rel
        assert (HTML_DIR / "llms.txt").exists(), "llms.txt"

    def test_key_xml_pages_exist(self):
        for rel in [
            "index.xml",
            "about.xml",
            "architecture.xml",
            "binary-tree-model.xml",
            "getting-started.xml",
            "testing.xml",
            "llms.xml",
            "reference/index.xml",
            "reference/source-tree.xml",
            "reference/python-api.xml",
        ]:
            assert (XML_DIR / rel).exists(), rel
        assert (XML_DIR / "llms.txt").exists(), "llms.txt"


class TestCrossReferences:
    def test_all_packet_links_resolve(self):
        broken: list[str] = []
        for doc_file in packet_pages():
            if doc_file.suffix not in {".md", ".txt"}:
                continue
            text = doc_file.read_text()
            for link_text, target in _extract_doc_links(text):
                resolved = (doc_file.parent / target).resolve()
                if not resolved.exists():
                    broken.append(f"{doc_file.relative_to(DOCS_DIR)}: [{link_text}]({target})")
        assert not broken, "Broken packet links:\n" + "\n".join(broken)

    def test_heading_hierarchy_is_coherent(self):
        failures: list[str] = []
        for doc_file in packet_pages():
            if doc_file.suffix not in {".md", ".txt"}:
                continue
            levels = _extract_heading_levels(doc_file.read_text())
            if not levels:
                continue
            if levels[0] != 1:
                failures.append(f"{doc_file.relative_to(DOCS_DIR)}: first heading is not H1")
                continue
            for previous, current in zip(levels, levels[1:]):
                if current > previous + 1:
                    failures.append(
                        f"{doc_file.relative_to(DOCS_DIR)}: heading jump H{previous} -> H{current}"
                    )
                    break
        assert not failures, "Incoherent heading hierarchy:\n" + "\n".join(failures)


class TestNavigation:
    def test_forward_path_exists_on_key_pages(self):
        required = [
            DOCS_DIR / "index.md",
            DOCS_DIR / "about.md",
            DOCS_DIR / "architecture.md",
            DOCS_DIR / "binary-tree-model.md",
            DOCS_DIR / "getting-started.md",
            DOCS_DIR / "testing.md",
            DOCS_DIR / "llms.txt",
            REFERENCE_DIR / "index.md",
            REFERENCE_DIR / "source-tree.md",
        ]
        for path in required:
            assert "## Next" in path.read_text(), str(path.relative_to(DOCS_DIR))

    def test_home_start_here_route_matches_current_contract(self):
        text = (DOCS_DIR / "index.md").read_text()
        assert _extract_section_targets(text, "## Start here") == [
            "about",
            "architecture",
            "binary-tree-model",
            "llms",
            "development/index",
            "getting-started",
            "reference/index",
        ]

    def test_reference_index_reading_order_matches_nav(self):
        text = (REFERENCE_DIR / "index.md").read_text()
        assert _extract_section_targets(text, "## Read these first") == _get_toctree_entries(
            text, None
        )

    def test_home_and_llms_state_reading_order(self):
        assert "TL;DR" in (HTML_DIR / "index.html").read_text()
        assert "What this site covers" in (HTML_DIR / "index.html").read_text()
        assert "Why this matters for the next phase" in (HTML_DIR / "index.html").read_text()
        assert "Read in this order" in (HTML_DIR / "llms.html").read_text()
        assert "If the task is arbitrary-tree migration" in (HTML_DIR / "llms.html").read_text()
        assert "Read these first" in (HTML_DIR / "reference" / "index.html").read_text()

    def test_markdown_tables_render_as_html_tables(self):
        for rel in ["about.html", "testing.html", "reference/source-tree.html"]:
            html = (HTML_DIR / rel).read_text()
            assert "<table" in html, rel
            assert "| Path | Role |" not in html, rel


class TestBuiltOutputs:
    def test_all_packet_pages_build_in_html_and_xml(self):
        missing: list[str] = []
        for doc_file in packet_pages():
            rel = doc_file.relative_to(DOCS_DIR)
            html_path = HTML_DIR / rel.with_suffix(".html")
            xml_path = XML_DIR / rel.with_suffix(".xml")
            if not html_path.exists():
                missing.append(f"{rel}: missing HTML")
            if not xml_path.exists():
                missing.append(f"{rel}: missing XML")
        assert not missing, "Built artifact missing.\n" + "\n".join(missing)

    def test_all_packet_links_resolve_to_built_pages(self):
        broken: list[str] = []
        for doc_file in packet_pages():
            if doc_file.suffix not in {".md", ".txt"}:
                continue
            text = doc_file.read_text()
            for link_text, target in _extract_doc_links(text):
                resolved_src = (doc_file.parent / target).resolve()
                if not resolved_src.exists():
                    broken.append(
                        f"{doc_file.relative_to(DOCS_DIR)}: [{link_text}]({target}) source not found"
                    )
                    continue
                norm = _normalize_doc_target(target)
                built = (HTML_DIR / doc_file.parent.relative_to(DOCS_DIR) / norm).with_suffix(".html")
                if not built.exists():
                    broken.append(
                        f"{doc_file.relative_to(DOCS_DIR)}: [{link_text}]({target}) built page not found"
                    )
        assert not broken, "Link target does not resolve to a built page.\n" + "\n".join(broken)
