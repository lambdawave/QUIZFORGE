"""
performance.py — per-topic performance tracking + persistence + adaptation.

State lives in performance.json next to main.py (path overridable). The schema is:

    {
      "topics": {
        "<topic_num>": {
          "title":      "Supervised Learning",
          "attempts":   <int>,
          "scores":     [<float 0-10>, ...],   # full history, ordered
          "difficulty": "easy" | "medium" | "hard"
        },
        ...
      }
    }

Adaptation rule (from the spec):
    avg score (over a small recent window) > 7   → bump difficulty up
    avg score                              < 4   → bump difficulty down
    otherwise                                    → stay

We use a window of the last `ADAPT_WINDOW` scores rather than the most recent
single score so a single lucky/unlucky question doesn't whip the difficulty
back and forth — see DECISIONS.md §3.
"""

import json
import os
from typing import Dict, List, Optional

DIFFICULTY_LADDER = ["easy", "medium", "hard"]
ADAPT_WINDOW = 3      # number of recent scores averaged for adaptation
ADAPT_MIN_ATTEMPTS = 2  # need at least this many scores before adapting
UP_THRESHOLD = 7.0    # > 70%
DOWN_THRESHOLD = 4.0  # < 40%

DEFAULT_PERFORMANCE_PATH = "performance.json"


class Performance:
    """In-memory performance state with load/save helpers."""

    def __init__(self, path: str = DEFAULT_PERFORMANCE_PATH,
                 known_topics: Optional[Dict[int, str]] = None):
        self.path = path
        self.topics: Dict[int, Dict] = {}
        self._load()
        if known_topics:
            for num, title in known_topics.items():
                self._ensure(num, title)

    # ----- persistence ------------------------------------------------

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            return
        for k, v in (data.get("topics") or {}).items():
            try:
                self.topics[int(k)] = {
                    "title": str(v.get("title", "")),
                    "attempts": int(v.get("attempts", 0)),
                    "scores": [float(s) for s in v.get("scores", [])],
                    "difficulty": str(v.get("difficulty", "easy")),
                }
            except (TypeError, ValueError):
                continue

    def save(self):
        payload = {
            "topics": {
                str(num): {
                    "title": data["title"],
                    "attempts": data["attempts"],
                    "scores": data["scores"],
                    "difficulty": data["difficulty"],
                }
                for num, data in self.topics.items()
            }
        }
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    # ----- topic state ------------------------------------------------

    def _ensure(self, topic_num: int, title: str):
        if topic_num not in self.topics:
            self.topics[topic_num] = {
                "title": title,
                "attempts": 0,
                "scores": [],
                "difficulty": "easy",
            }
        elif not self.topics[topic_num]["title"]:
            self.topics[topic_num]["title"] = title

    def get_difficulty(self, topic_num: int) -> str:
        if topic_num not in self.topics:
            return "easy"
        return self.topics[topic_num]["difficulty"]

    def avg_score(self, topic_num: int) -> Optional[float]:
        if topic_num not in self.topics:
            return None
        scores = self.topics[topic_num]["scores"]
        if not scores:
            return None
        return sum(scores) / len(scores)

    def attempts(self, topic_num: int) -> int:
        return self.topics.get(topic_num, {}).get("attempts", 0)

    # ----- recording + adaptation -------------------------------------

    def record(self, topic_num: int, topic_title: str, score: float) -> str:
        """Append a score for a topic and adapt difficulty.

        Returns the (possibly updated) difficulty so the caller can show the
        student "→ next question on this topic will be harder/easier".
        """
        self._ensure(topic_num, topic_title)
        t = self.topics[topic_num]
        t["scores"].append(float(score))
        t["attempts"] += 1

        # Don't adapt off a single data point — see DECISIONS.md §3.
        if len(t["scores"]) >= ADAPT_MIN_ATTEMPTS:
            recent = t["scores"][-ADAPT_WINDOW:]
            avg = sum(recent) / len(recent)
            cur = t["difficulty"]
            idx = DIFFICULTY_LADDER.index(cur)
            if avg > UP_THRESHOLD and idx < len(DIFFICULTY_LADDER) - 1:
                t["difficulty"] = DIFFICULTY_LADDER[idx + 1]
            elif avg < DOWN_THRESHOLD and idx > 0:
                t["difficulty"] = DIFFICULTY_LADDER[idx - 1]
        return t["difficulty"]

    # ----- introspection (used by /stats and tools) -------------------

    def summary(self) -> List[Dict]:
        """One row per known topic, sorted by topic number."""
        rows = []
        for num in sorted(self.topics):
            t = self.topics[num]
            rows.append({
                "topic_num": num,
                "title": t["title"],
                "attempts": t["attempts"],
                "avg_score": round(self.avg_score(num) or 0.0, 2),
                "difficulty": t["difficulty"],
            })
        return rows

    def weak_topics(self, threshold: float = 7.0,
                    min_attempts: int = 2) -> List[Dict]:
        """Topics where avg_score is below threshold AND we have enough data
        to trust that conclusion. See DECISIONS.md §4 Q2 — sparse data is the
        reason min_attempts exists."""
        out = []
        for row in self.summary():
            if row["attempts"] < min_attempts:
                continue
            if row["avg_score"] < threshold:
                out.append(row)
        out.sort(key=lambda r: r["avg_score"])
        return out
