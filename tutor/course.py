"""Find the course page that fits a question (BM25 over the "## " sections of tutor/course/*.md).

BM25 in short: a section scores higher when it contains the question's words, rare words count more than
common ones, and long sections get no advantage. No model and no GPU are needed.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

FOLDER = Path(__file__).parent / "course"
STOP = set("""a an and are as at be but by can do does for from give go have help how i if in into is it its let me my need no not of on or
please should show so solve step tell than that the them then there these they this to use using want was we what when where which who why will
with would you your explain write find example mean means work works get number numbers many much""".split())


def words(text: str) -> list[str]:
    text = re.sub(r"%|\bpercent\b", " percentage ", text.lower())
    found = re.findall(r"[a-z]+", text)
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in found if w not in STOP]


@dataclass(frozen=True)
class Section:
    file: str
    title: str
    text: str


def load(folder: Path = FOLDER) -> list[Section]:
    out = []
    for path in sorted(folder.glob("*.md")):
        for part in re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[1:]:
            title, _, body = part.partition("\n")
            out.append(Section(path.name, title.strip(), body.strip()))
    if not out:
        raise ValueError(f"no course sections in {folder}")
    return out


class Index:
    def __init__(self, sections: list[Section]):
        self.sections = sections
        self.counts = [Counter(words(s.title) * 3 + words(s.text)) for s in sections]
        self.sizes = [sum(c.values()) for c in self.counts]
        self.mean = sum(self.sizes) / len(sections)
        seen = Counter(w for c in self.counts for w in c)
        self.idf = {w: math.log(1 + (len(sections) - n + 0.5) / (n + 0.5)) for w, n in seen.items()}

    def find(self, question: str) -> Section | None:
        """Best section, or None when it shares too little with the question. A wrong source is worse than none."""
        asked = set(words(question))
        best, best_score = None, 0.0
        for section, count, size in zip(self.sections, self.counts, self.sizes):
            hits = [w for w in asked if w in count]
            in_title = set(hits) & set(words(section.title))
            if not in_title and len(hits) < 3:
                continue
            score = sum(self.idf[w] * count[w] * 2.2 / (count[w] + 1.2 * (0.25 + 0.75 * size / self.mean)) for w in hits)
            if score > best_score:
                best, best_score = section, score
        return best
