"""
notes.py — parses a notes file into structured topics.

A "topic" is a numbered section (e.g. "2. Supervised Learning") followed by an
underline of '-' or '=' characters and then prose paragraphs until the next
numbered section or end of file.

The parser tracks line numbers so every downstream question can prove its
provenance: each question carries a `source_lines` field pointing back into the
notes. This is QuizForce's grounding contract — the notes file is the only
source of truth.
"""

import re
from dataclasses import dataclass, field
from typing import List


@dataclass
class Topic:
    number: int
    title: str
    body: str
    paragraphs: List[str] = field(default_factory=list)
    start_line: int = 0   # 1-indexed line where the section header sits
    end_line: int = 0     # exclusive — first line of the next section, or EOF+1


_SECTION_HEADER = re.compile(r"^(\d+)\.\s+(.+?)\s*$")
_UNDERLINE = re.compile(r"^[-=]{3,}\s*$")


def parse_notes(path: str) -> List[Topic]:
    """Parse a notes file into a list of Topic objects, in order."""
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    section_starts = []
    for i, line in enumerate(lines):
        m = _SECTION_HEADER.match(line)
        if not m:
            continue
        # Require an underline on the next line so we don't catch numbered
        # list items inside a section body.
        if i + 1 < len(lines) and _UNDERLINE.match(lines[i + 1]):
            section_starts.append((i, int(m.group(1)), m.group(2).strip()))

    topics: List[Topic] = []
    for idx, (line_idx, num, title) in enumerate(section_starts):
        content_start = line_idx + 2  # skip the header and the underline
        content_end = (
            section_starts[idx + 1][0] if idx + 1 < len(section_starts) else len(lines)
        )
        body_lines = lines[content_start:content_end]
        body = "".join(body_lines).strip()
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        topics.append(
            Topic(
                number=num,
                title=title,
                body=body,
                paragraphs=paragraphs,
                start_line=line_idx + 1,
                end_line=content_end + 1,
            )
        )
    return topics


def get_source_excerpt(path: str, lines_range) -> str:
    """Return the raw text spanning the given 1-indexed (start, end) line range,
    inclusive on both ends. Used by the study plan to point the user at the
    exact lines a missed question came from."""
    start, end = lines_range
    with open(path, "r", encoding="utf-8") as f:
        all_lines = f.readlines()
    return "".join(all_lines[start - 1 : end]).rstrip()


if __name__ == "__main__":
    import sys
    topics = parse_notes(sys.argv[1] if len(sys.argv) > 1 else "ml_basics.txt")
    for t in topics:
        print(f"[{t.number}] {t.title}  (lines {t.start_line}-{t.end_line - 1}, "
              f"{len(t.paragraphs)} paragraphs)")
