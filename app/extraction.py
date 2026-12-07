"""Turn the PDF into structured blocks.

We use `pdftotext -layout` (poppler) rather than a plain text dump because the book's
tables are set with aligned columns and several facts are drawn *inside* figures.
Layout mode keeps both. Each block keeps: kind, label, caption, section, PDF page.
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from typing import Optional

from . import config

LABEL = r"(?:[A-Z]\.)?\d+(?:\.\d+)+"
CAP_TABLE = re.compile(rf"^\s*Table\s+({LABEL})\.\s*(.*)$")
# The lookahead stops us mistaking inline "Figure 3.3.1 illustrates..." for a
# caption and backtracking to "Figure 3.3.". Real captions start with a capital.
CAP_FIG = re.compile(rf"^\s*Figure\s+({LABEL})\.\s+([A-Za-z].*)$")
# Real headings start at column 0; running headers and figure labels are indented.
SECTION = re.compile(r"^(\d+(?:\.\d+)+)\s+([A-Za-z][^\n]{2,70})$")
APPENDIX_SECTION = re.compile(r"^(A\.\d+)\s+([A-Z][^\n]{2,70})$")
DEFINITION = re.compile(rf"^\s*Definition\s+({LABEL})\s*\((.*?)\)\s*(.*)$")
WORKED = re.compile(r"^\s*Worked Example:\s*(.*)$")
KEY_IDEA = re.compile(r"^\s*Key Idea\s*(.*)$")
FORMULA_NO = re.compile(rf"\(({LABEL})\)\s*$")

RUNNING_HEADER = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*|[ivx]+)\s+[A-Z][A-Z\s\-–:,.']{5,}(?:\s+\d{1,2})?\s*$"
)


@dataclass
class Block:
    type: str
    text: str
    section: str
    page: int
    label: str = ""
    caption: str = ""
    raw_lines: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "type": self.type,
            "text": self.text,
            "section": self.section,
            "page": self.page,
            "label": self.label,
            "caption": self.caption,
            "raw_lines": self.raw_lines,
        }


def page_text(page: int) -> str:
    out = subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", "-f", str(page), "-l", str(page),
         str(config.PDF_PATH), "-"],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.replace("\f", "")


def clean_lines(page: int) -> list[str]:
    raw_lines = page_text(page).splitlines()
    lines = []
    for idx, raw in enumerate(raw_lines):
        s = raw.rstrip()
        if not s.strip():
            lines.append("")
            continue
        if "CHAPTER" in s or "C HAPTER" in s:
            continue
        if RUNNING_HEADER.match(s):
            continue
        # Only the bottom-of-page footer is a page number. A bare "1" in the
        # middle of a page is the numerator of the sigmoid formula.
        if re.fullmatch(r"\s*\d{1,2}\s*", s) and idx >= len(raw_lines) - 2 \
                and s.strip() == str(page - 4):
            continue
        lines.append(s)
    return lines


def is_marker(line: str) -> bool:
    return bool(
        CAP_TABLE.match(line) or CAP_FIG.match(line) or DEFINITION.match(line)
        or WORKED.match(line) or KEY_IDEA.match(line) or SECTION.match(line)
        or APPENDIX_SECTION.match(line)
    )


def collect_indented(lines: list[str], i: int) -> tuple[list[str], int]:
    """Collect a paragraph whose continuation lines are indented (definitions etc.)."""
    out = [lines[i]]
    i += 1
    while i < len(lines):
        if not lines[i].strip():
            nxt = i + 1
            while nxt < len(lines) and not lines[nxt].strip():
                nxt += 1
            if nxt < len(lines) and lines[nxt].startswith(("    ", "\t")) and not is_marker(lines[nxt]):
                out.append("")
                i = nxt
                continue
            break
        if is_marker(lines[i]):
            break
        out.append(lines[i])
        i += 1
    while out and not out[-1].strip():
        out.pop()
    return out, i


def parse_page(page: int, section: str) -> tuple[list[Block], str]:
    lines = clean_lines(page)
    blocks: list[Block] = []
    prose: list[tuple[int, str]] = []

    def flush_prose() -> None:
        if not prose:
            return
        text = "\n".join(l.rstrip() for _, l in prose).strip()
        if text:
            blocks.append(Block("text", text, section, page, raw_lines=[l for _, l in prose]))
        prose.clear()

    i = 0
    while i < len(lines):
        line = lines[i]

        m = SECTION.match(line) or APPENDIX_SECTION.match(line)
        if m:
            flush_prose()
            section = f"{m.group(1)} {m.group(2)}".strip()
            i += 1
            continue

        m = CAP_TABLE.match(line)
        if m:
            flush_prose()
            label, caption = m.group(1), m.group(2).strip()
            i += 1
            # Captions sometimes wrap; a blank line always separates them from rows.
            while i < len(lines) and lines[i].strip() and not is_marker(lines[i]):
                caption += " " + lines[i].strip()
                i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            rows: list[str] = []
            while i < len(lines) and lines[i].strip() and not is_marker(lines[i]):
                rows.append(lines[i].rstrip())
                i += 1
            text = f"Table {label}. {caption}\n" + "\n".join(rows)
            blocks.append(Block("table", text, section, page, label=f"Table {label}",
                                caption=caption, raw_lines=rows))
            continue

        m = CAP_FIG.match(line)
        if m:
            label, caption = m.group(1), m.group(2).strip()
            # The drawing's own text sits directly above the caption, separated
            # from prose by a blank line. Recover it as searchable figure text.
            # Figure drawings are centred/indented and may contain blank gaps
            # (e.g. the levels of a decision tree). Prose starts at column 0.
            j = i - 1
            scanned = 0
            while j >= 0 and scanned < 25:
                if not lines[j].strip():
                    j -= 1
                    scanned += 1
                    continue
                if len(lines[j]) - len(lines[j].lstrip()) < 2:
                    break
                j -= 1
                scanned += 1
            body = [l.rstrip() for l in lines[j + 1:i] if l.strip()]
            prose = [(idx, l) for idx, l in prose if idx <= j]
            flush_prose()
            i += 1
            while i < len(lines) and lines[i].strip() and not is_marker(lines[i]):
                caption += " " + lines[i].strip()
                i += 1
            body_text = "\n".join(body).strip()
            text = f"Figure {label}. {caption}\n" + (f"Text drawn in the figure:\n{body_text}" if body_text else "")
            blocks.append(Block("figure", text, section, page, label=f"Figure {label}",
                                caption=caption, raw_lines=body))
            continue

        m = DEFINITION.match(line)
        if m:
            flush_prose()
            label, title, rest = m.groups()
            taken, i = collect_indented(lines, i)
            text = "\n".join(taken).strip()
            blocks.append(Block("definition", text, section, page,
                                label=f"Definition {label}", caption=title,
                                raw_lines=taken))
            continue

        m = WORKED.match(line)
        if m:
            flush_prose()
            taken, i = collect_indented(lines, i)
            blocks.append(Block("worked_example", "\n".join(taken).strip(), section, page,
                                caption=m.group(1).strip(), raw_lines=taken))
            continue

        m = KEY_IDEA.match(line)
        if m:
            flush_prose()
            taken, i = collect_indented(lines, i)
            blocks.append(Block("key_idea", "\n".join(taken).strip(), section, page,
                                caption="Key Idea", raw_lines=taken))
            continue

        if FORMULA_NO.search(line) and not line.lstrip().startswith("Definition"):
            flush_prose()
            label = FORMULA_NO.search(line).group(1)
            j = i - 1
            formula: list[str] = []
            while j >= 0 and lines[j].strip() and len(formula) < 5:
                formula.insert(0, lines[j].rstrip())
                j -= 1
            prose = [(idx, l) for idx, l in prose if idx <= j]
            formula.append(line.rstrip())
            i += 1
            blocks.append(Block("formula", "\n".join(formula).strip(), section, page,
                                label=f"Formula ({label})", raw_lines=formula))
            continue

        if not line.strip():
            flush_prose()
            i += 1
            continue

        prose.append((i, line))
        i += 1

    flush_prose()
    return blocks, section


def section_map() -> dict[str, str]:
    """Number -> exact heading, used to repair page-boundary section drift."""
    mapping: dict[str, str] = {}
    for page in range(config.FIRST_PDF_PAGE, config.LAST_PDF_PAGE + 1):
        for line in clean_lines(page):
            m = SECTION.match(line) or APPENDIX_SECTION.match(line)
            if m:
                mapping[m.group(1)] = f"{m.group(1)} {m.group(2)}".strip()
    return mapping


FORMULA_TAG = re.compile(r"\(((?:\d+\.){2}\d+)\)\s*$")


def extract_formulas() -> list[dict]:
    """Numbered formulas, including those printed inside a definition block."""
    found: list[dict] = []
    seen: set[str] = set()
    section = ""
    for page in range(config.FIRST_PDF_PAGE, config.LAST_PDF_PAGE + 1):
        lines = clean_lines(page)
        for i, line in enumerate(lines):
            heading = SECTION.match(line) or APPENDIX_SECTION.match(line)
            if heading:
                section = f"{heading.group(1)} {heading.group(2)}".strip()
            tag = FORMULA_TAG.search(line)
            if not tag or tag.group(1) in seen:
                continue
            seen.add(tag.group(1))
            start, end = i, i
            while start > 0 and lines[start - 1].strip():
                start -= 1
            while end + 1 < len(lines) and lines[end + 1].strip():
                end += 1
            body = [l.strip() for l in lines[start:end + 1] if l.strip()]
            found.append({
                "number": tag.group(1),
                "pdf_page": page,
                "section": section,
                "text": "\n".join(body),
            })
    return found


def extract_all() -> list[Block]:
    blocks: list[Block] = []
    section = ""
    for page in range(config.FIRST_PDF_PAGE, config.LAST_PDF_PAGE + 1):
        page_blocks, section = parse_page(page, section)
        blocks.extend(page_blocks)

    # A figure or table can land on the page after its section heading (and
    # after the next heading has begun). The label itself encodes the section,
    # so use that as the authoritative citation when available.
    # A page can open with the chapter title before its first numbered
    # section. Those leading blocks inherit the first section on that page.
    for i, block in enumerate(blocks):
        if not block.section:
            for later in blocks[i + 1:]:
                if later.page == block.page and later.section:
                    block.section = later.section
                    break

    mapping = section_map()
    for block in blocks:
        parts = block.label.split()
        if len(parts) < 2 or parts[0] not in {"Table", "Figure", "Definition", "Formula"}:
            continue
        bits = parts[-1].strip("()").split(".")
        prefix = ".".join(bits[:-1]) if len(bits) > 1 else bits[0]
        if prefix in mapping:
            block.section = mapping[prefix]
    return blocks


if __name__ == "__main__":
    for b in extract_all():
        print(f"p{b.page:02d} {b.type:14s} {b.label:22s} {b.section[:38]:38s} {b.text[:70]!r}")
