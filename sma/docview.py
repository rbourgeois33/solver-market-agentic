"""`sma doc`: docs/decks.md for one library, so the agent reads only what applies to its campaign.

Kept: everything that is not library-specific. Dropped, for the other libraries:
  - table rows whose first cell is a library name (hypre | muelu | petsc);
  - fenced code blocks containing a `lib: <name>` line;
  - the paragraph or list item following a `<!-- lib: name[,name] -->` marker (markers are never shown).
A TOPIC keeps only the sections (## headings) whose title contains it (case-insensitive).
"""
from __future__ import annotations

import re

from . import REPO_DIR
from .deck import LIBS

MARK = re.compile(r"^<!--\s*lib:\s*([\w, ]+?)\s*-->\s*$")
ROW = re.compile(r"^\|\s*([A-Za-z]+)\s*\|")
LIBLINE = re.compile(r"^lib:\s*(\w+)")


def _filter(lines: list[str], lib: str | None) -> list[str]:
    out, i, skip_item = [], 0, False
    while i < len(lines):
        l = lines[i]
        m = MARK.match(l)
        if m:
            skip_item = lib is not None and lib not in [x.strip() for x in m.group(1).split(",")]
            i += 1
            if skip_item:  # drop the next item: a paragraph, or one list item with its indented lines
                first = True
                while i < len(lines) and lines[i].strip() and (first or not lines[i].startswith("- ")):
                    first = False
                    i += 1
            continue
        if l.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            block = lines[i:j + 1]
            libs = {mm.group(1) for x in block if (mm := LIBLINE.match(x))}
            if lib is None or not libs or lib in libs or len(libs) > 1:
                out += block
            i = j + 1
            continue
        r = ROW.match(l)
        if lib and r and r.group(1) in LIBS and r.group(1) != lib:
            i += 1
            continue
        out.append(l)
        i += 1
    return out


def render(lib: str | None, topic: str | None = None) -> str:
    text = (REPO_DIR / "docs" / "decks.md").read_text()
    parts = re.split(r"(?m)^(?=## )", text)
    keep = [p for p in parts if topic is None or (p.startswith("## ") and topic.lower() in p.splitlines()[0].lower())]
    if not keep:
        titles = [p.splitlines()[0][3:] for p in parts if p.startswith("## ")]
        return f"no section matches {topic!r}; sections: " + "; ".join(titles)
    out = "\n".join("\n".join(_filter(p.rstrip("\n").split("\n"), lib)) for p in keep)
    return re.sub(r"\n{3,}", "\n\n", out).strip() + (f"\n\n(docs/decks.md for {lib}: other libraries left out)"
                                                      if lib else "")
