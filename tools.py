"""
tools.py — function-calling tools the LLM uses to build a study plan (M4).

Three tools, registered in OpenAI function-calling schema:

  * get_performance_summary()           — one row per topic with attempts,
                                          avg_score, current difficulty
  * get_weak_topics(threshold)          — topics below threshold (with a
                                          minimum-attempts guard)
  * get_notes_outline()                 — list of topic numbers + titles in
                                          the notes; the LLM uses this as the
                                          authoritative whitelist of topics
                                          it is allowed to mention in the plan

DECISIONS.md §4 covers two failure modes this design defends against:
  Q1 hallucinations  — the LLM might invent a topic that isn't in the notes.
                       `validate_plan_topics` rejects any plan entry whose
                       topic isn't in `get_notes_outline()`.
  Q2 sparse data     — `get_weak_topics` requires `min_attempts` so a topic
                       with one fluky answer doesn't dominate the plan.

The actual LLM-driven planning loop lives in main.py and uses
`llm.chat_with_tools` to drive the function-calling loop.
"""

import json
from typing import Dict, List, Any

from performance import Performance


# ---------------------------------------------------------------------------
# Tool schema (OpenAI function-calling spec)
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_performance_summary",
            "description": "Return one row per topic the student has attempted, with attempts count, average score (0-10), and current difficulty level (easy/medium/hard).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weak_topics",
            "description": "Return topics whose average score is BELOW the given threshold AND that have a minimum number of attempts (so single-question outliers don't dominate). Sorted weakest-first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "threshold": {
                        "type": "number",
                        "description": "Score threshold on a 0-10 scale (e.g. 7.0 means 'below 70%').",
                    },
                    "min_attempts": {
                        "type": "integer",
                        "description": "Minimum attempts a topic must have before it is considered. Defaults to 2.",
                    },
                },
                "required": ["threshold"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_notes_outline",
            "description": "Return the authoritative list of topics in the notes file (topic_num + title). This is the ONLY whitelist of topic names you may use in the study plan. Any topic not in this list does not exist and must not be mentioned.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


# ---------------------------------------------------------------------------
# Tool handlers — bound at runtime to a Performance object + topic outline
# ---------------------------------------------------------------------------


def make_tool_handlers(perf: Performance, outline: List[Dict[str, Any]]):
    """Return a {tool_name: callable} dict closing over the live perf state.

    `outline` is a list of {"topic_num": int, "title": str} drawn from the
    notes file. We keep it precomputed because it never changes during a
    session.
    """
    def get_performance_summary():
        return {"summary": perf.summary()}

    def get_weak_topics(threshold: float, min_attempts: int = 2):
        return {
            "threshold": threshold,
            "min_attempts": min_attempts,
            "weak_topics": perf.weak_topics(threshold=threshold,
                                            min_attempts=min_attempts),
        }

    def get_notes_outline():
        return {"outline": outline}

    return {
        "get_performance_summary": get_performance_summary,
        "get_weak_topics": get_weak_topics,
        "get_notes_outline": get_notes_outline,
    }


# ---------------------------------------------------------------------------
# Plan-output validation — DECISIONS.md §4 Q1
# ---------------------------------------------------------------------------


def validate_plan_topics(plan_json_text: str,
                         outline: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Parse the plan JSON the LLM returns and reject any item whose topic
    isn't in the notes outline.

    Returns: {
        "plan":     [valid items, in order],
        "rejected": [{"reason": str, "item": dict}, ...],
        "raw":      original parse (or None if unparseable),
    }
    """
    try:
        data = json.loads(plan_json_text)
    except json.JSONDecodeError:
        return {"plan": [], "rejected": [], "raw": None,
                "parse_error": "plan response was not valid JSON"}

    items = data.get("plan") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return {"plan": [], "rejected": [], "raw": data,
                "parse_error": "no `plan` array in response"}

    valid_titles = {row["title"].strip().lower() for row in outline}
    valid_nums = {row["topic_num"] for row in outline}

    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            rejected.append({"reason": "not an object", "item": item})
            continue
        title = str(item.get("topic", "")).strip()
        num = item.get("topic_num")
        title_ok = title.lower() in valid_titles
        num_ok = isinstance(num, int) and num in valid_nums
        if title_ok or num_ok:
            accepted.append(item)
        else:
            rejected.append({
                "reason": f"topic '{title}' not found in notes outline",
                "item": item,
            })

    return {"plan": accepted, "rejected": rejected, "raw": data}
