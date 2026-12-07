"""Semantic, structure- and page-aware splitter.

Unlike :class:`TokenSplitter`, which cuts text at a fixed token budget
(1024 tokens with 256 overlapping by default), :class:`SemanticSplitter`
first parses the document into structural blocks (headings + paragraphs),
groups them into coherent sections, and packs whole sections into chunks.

Consequences:

* content that belongs together (e.g. symptom / cause / diagnostic /
  solution written under the same heading) stays in the same chunk;
* a section is allowed to span several pages, so related content is kept
  together even when it crosses a page boundary (disable with
  ``respect_page_boundary=True``);
* a section larger than ``max_chunk_size`` is split on paragraph
  boundaries, with the section heading repeated as a header so the
  context is never lost.

Each output chunk carries metadata describing where it comes from:
``page_label`` (first page), ``page_labels`` (all pages), ``section_title``,
``section_path``, ``splitter_type="semantic"`` and ``token_count``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from kotaemon.base import Document, Param

from . import (  # defined in splitters/__init__.py (imported after BaseSplitter there)
    BaseSplitter,
)

# markdown heading: "## Title"
_HEADING_MD = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
# numbered heading: "1.2.3 Title" / "1.2) Title"
_HEADING_NUM = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+(\S.*)$")
# short standalone line used as a section title (not a bullet, not a list item)
_HEADING_SHORT = re.compile(r"^[^\n.!?;:]{3,90}$")
_BULLET = re.compile(r"^[-*•▪◦]\s+|^\d+[.)]\s+")


def default_token_counter(text: str) -> int:
    """Count tokens with tiktoken when available, else approximate (4 chars/token)."""
    if not text:
        return 0
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return max(1, len(text) // 4)


@dataclass
class Block:
    """A structural block of a document: heading or paragraph."""

    kind: str  # "heading" | "paragraph"
    text: str
    level: int = 0  # heading level (0 = not a heading)
    title: str = ""


@dataclass
class Section:
    """A heading plus all the content that belongs to it.

    A section may span several pages (``page_labels``); that is what keeps
    related content (symptom / cause / diagnostic / solution) together even
    when it crosses a page boundary.
    """

    title: str
    title_path: list[str]
    level: int
    header: str = ""  # raw heading line, e.g. "## Panne moteur"
    text: str = ""  # heading + body
    paragraphs: list[str] = field(default_factory=list)
    page_labels: list[Any] = field(default_factory=list)


def _is_heading(line: str, prev_blank: bool) -> tuple[bool, int, str]:
    """Detect whether a line is a section heading. Returns (is_heading, level, title).

    ``prev_blank`` tells whether the previous line was blank (or start of text):
    a heading must stand on its own line.
    """
    stripped = line.strip()
    if not stripped or not prev_blank or _BULLET.match(stripped):
        return False, 0, ""
    m = _HEADING_MD.match(stripped)
    if m:
        return True, len(m.group(1)), m.group(2).strip()
    m = _HEADING_NUM.match(stripped)
    if m:
        # numbered heading, e.g. "1.2.3 Titre" (plain list items "1. texte"
        # were already excluded by _BULLET above)
        return True, m.group(1).count(".") + 1, stripped
    # short standalone line, no terminal punctuation, not starting with a
    # lowercase letter (heuristic for "Symptôme", "CAUSES", ...)
    if (
        prev_blank
        and _HEADING_SHORT.match(stripped)
        and stripped[-1] not in ".!?;:"
        and not stripped[0].islower()
        and len(stripped.split()) <= 12
    ):
        return True, 3, stripped
    return False, 0, ""


def parse_blocks(text: str) -> list[Block]:
    """Split raw text into structural blocks (headings and paragraphs)."""
    lines = text.splitlines()
    blocks: list[Block] = []
    paragraph_lines: list[str] = []

    def flush_paragraph():
        if paragraph_lines:
            para = "\n".join(paragraph_lines).strip()
            if para:
                blocks.append(Block(kind="paragraph", text=para))
            paragraph_lines.clear()

    for i, line in enumerate(lines):
        prev_blank = (i == 0) or (not lines[i - 1].strip())
        is_heading, level, title = _is_heading(line, prev_blank)
        if is_heading:
            flush_paragraph()
            blocks.append(
                Block(kind="heading", text=line.strip(), level=level, title=title)
            )
        elif not line.strip():
            # blank line: paragraph boundary
            flush_paragraph()
        else:
            paragraph_lines.append(line)
    flush_paragraph()
    return blocks


def build_sections(
    blocks_with_page: list[tuple[Block, Any]],
    respect_page_boundary: bool = False,
) -> list[Section]:
    """Group blocks into sections: each heading starts a new section that
    swallows the following paragraphs until the next heading of same or
    higher level.

    ``blocks_with_page`` is a list of (block, page_label). Sections are built
    across the whole stream of blocks, so a section may span several pages
    unless ``respect_page_boundary`` is True (then the section is cut at each
    page boundary and re-opened on the next page with the same heading).
    """
    sections: list[Section] = []
    title_stack: list[tuple[int, str]] = []  # (level, title)

    current: Section | None = None

    def close_current():
        nonlocal current
        if current is not None:
            parts = ([current.title] if current.title else []) + current.paragraphs
            current.text = "\n\n".join(parts).strip()
            sections.append(current)
            current = None

    def open_section(
        title: str, title_path: list[str], level: int, page: Any, header: str = ""
    ) -> Section:
        return Section(
            title=title,
            title_path=list(title_path),
            level=level,
            header=header,
            page_labels=[page] if page is not None else [],
        )

    for block, page in blocks_with_page:
        if block.kind == "heading":
            close_current()
            # pop deeper or equal levels from the stack
            while title_stack and title_stack[-1][0] >= block.level:
                title_stack.pop()
            title_stack.append((block.level, block.title))
            current = open_section(
                block.title, [t for _, t in title_stack], block.level, page, block.text
            )
        else:
            if current is None:
                # content before the first heading -> its own anonymous section
                current = open_section("", [], 0, page)
            elif respect_page_boundary and page not in current.page_labels:
                # cut the section at the page boundary, re-open on the new page
                saved = current
                close_current()
                current = open_section(
                    saved.title, saved.title_path, saved.level, page, saved.header
                )
            current.paragraphs.append(block.text)
            if page is not None and page not in current.page_labels:
                current.page_labels.append(page)
    close_current()
    return sections


class SemanticSplitter(BaseSplitter):
    """Split documents into semantically coherent chunks.

    Args:
        max_chunk_size: maximum number of tokens per chunk. Sections larger
            than this are split on paragraph boundaries (with the section
            heading repeated as header).
        min_chunk_size: sections smaller than this are merged with their
            neighbours when possible, to avoid tiny chunks.
        respect_page_boundary: if True, never mix pages inside one chunk
            (default False: a section may cross page boundaries so related
            content stays together).
        token_counter: callable text -> int, defaults to tiktoken-based count.
    """

    max_chunk_size: int = Param(1024, help="Maximum tokens per chunk")
    min_chunk_size: int = Param(64, help="Minimum tokens per chunk (merge target)")
    respect_page_boundary: bool = Param(
        False, help="If True, never mix pages within a chunk"
    )
    token_counter: Callable[[str], int] = Param(
        default_token_counter, help="Token counting function"
    )

    def _split_large_section(self, section: Section) -> list[Section]:
        """Split an oversized section on paragraph boundaries, repeating the
        section heading as a header on each piece."""
        if not section.paragraphs:
            return [section]
        header = section.header or section.title
        pieces: list[Section] = []
        buf: list[str] = []
        buf_tokens = self.token_counter(header) if header else 0
        for para in section.paragraphs:
            para_tokens = self.token_counter(para)
            if buf and buf_tokens + para_tokens > self.max_chunk_size:
                pieces.append(self._make_piece(section, header, buf))
                buf, buf_tokens = [], self.token_counter(header) if header else 0
            buf.append(para)
            buf_tokens += para_tokens
        if buf:
            pieces.append(self._make_piece(section, header, buf))
        return pieces

    def _make_piece(
        self, section: Section, header: str, paragraphs: list[str]
    ) -> Section:
        text = "\n\n".join(([header] if header else []) + paragraphs).strip()
        return Section(
            title=section.title,
            title_path=section.title_path,
            level=section.level,
            text=text,
            paragraphs=paragraphs,
            page_labels=list(section.page_labels),
        )

    def _pack(self, sections: list[Section]) -> list[list[Section]]:
        """Greedily pack sections into chunks of at most max_chunk_size tokens."""
        # first pass: split oversized sections
        units: list[Section] = []
        for section in sections:
            if self.token_counter(section.text) > self.max_chunk_size:
                units.extend(self._split_large_section(section))
            else:
                units.append(section)

        chunks: list[list[Section]] = []
        buf: list[Section] = []
        buf_tokens = 0
        for unit in units:
            unit_tokens = self.token_counter(unit.text)
            page_ok = True
            if self.respect_page_boundary and buf:
                buf_pages = {str(p) for s in buf for p in s.page_labels}
                if not any(str(p) in buf_pages for p in unit.page_labels):
                    page_ok = False
            if buf and not page_ok:
                # page boundary: close the current chunk, start a new one
                chunks.append(buf)
                buf, buf_tokens = [], 0
            elif buf and buf_tokens + unit_tokens > self.max_chunk_size:
                chunks.append(buf)
                buf, buf_tokens = [], 0
            buf.append(unit)
            buf_tokens += unit_tokens
        if buf:
            chunks.append(buf)

        # second pass: merge trailing tiny chunks into the previous one when possible
        merged: list[list[Section]] = []
        for chunk in chunks:
            chunk_tokens = sum(self.token_counter(s.text) for s in chunk)
            if (
                merged
                and chunk_tokens < self.min_chunk_size
                and not self.respect_page_boundary
            ):
                prev = merged[-1]
                prev_tokens = sum(self.token_counter(s.text) for s in prev)
                if prev_tokens + chunk_tokens <= self.max_chunk_size * 2:
                    merged[-1] = prev + chunk
                    continue
            merged.append(chunk)
        return merged

    def run(self, documents: list[Document], **kwargs) -> list[Document]:
        # Treat all input documents as one continuous stream (they usually are
        # the pages of a single file, in order): sections are built across the
        # whole stream so related content stays together even when it crosses
        # a page boundary.
        blocks_with_page: list[tuple[Block, Any]] = []
        first_meta: dict = {}
        for doc in documents:
            text = doc.text or ""
            if not text.strip():
                continue
            if not first_meta:
                first_meta = dict(doc.metadata)
            page_label = doc.metadata.get("page_label")
            for block in parse_blocks(text):
                blocks_with_page.append((block, page_label))

        if not blocks_with_page:
            return []

        sections = build_sections(
            blocks_with_page, respect_page_boundary=self.respect_page_boundary
        )
        packed = self._pack(sections)

        output: list[Document] = []
        for idx, chunk_sections in enumerate(packed):
            chunk_text = "\n\n".join(s.text for s in chunk_sections).strip()
            if not chunk_text:
                continue
            pages = sorted(
                {p for s in chunk_sections for p in s.page_labels},
                key=str,
            )
            meta = dict(first_meta)
            meta.update(
                {
                    "splitter_type": "semantic",
                    "chunk_index": idx,
                    "section_title": chunk_sections[0].title,
                    "section_path": chunk_sections[0].title_path,
                    "sections": [s.title for s in chunk_sections if s.title],
                    "page_labels": pages,
                    "token_count": self.token_counter(chunk_text),
                }
            )
            if pages:
                meta["page_label"] = pages[0]
            output.append(Document(text=chunk_text, metadata=meta))
        return output
