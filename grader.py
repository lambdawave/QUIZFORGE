"""
grader.py — grade student answers.

MCQs are graded by exact letter match (no LLM call needed).

Open-ended answers are graded by an LLM that sees:
  - the question
  - the source passage (the chunks the question was generated from)
  - the expected answer (load-bearing ideas)
  - the student answer

The LLM returns a 0-10 score and a one-line feedback string. The prompt is
written to enforce SEMANTIC EQUIVALENCE — paraphrases score the same as the
expected wording. See DECISIONS.md §2 for the full prompt and the discussion
of what breaks if the semantic-equivalence instruction is removed.
"""

from dataclasses import dataclass
from typing import List

from llm import chat_json
from quiz import MCQ, OpenQuestion
from rag import Chunk


@dataclass
class GradeResult:
    score: float          # 0.0 - 10.0
    feedback: str         # one-line: what was right / missing / wrong
    source_passage: str   # the chunk text the question was grounded in


# ---------------------------------------------------------------------------
# MCQ grading — purely deterministic
# ---------------------------------------------------------------------------


def grade_mcq(question: MCQ, user_answer: str) -> GradeResult:
    raw = (user_answer or "").strip().upper()
    if raw not in ("A", "B", "C", "D"):
        return GradeResult(
            score=0.0,
            feedback=f"Could not parse '{user_answer}'. Expected A, B, C, or D. "
                     f"Correct answer was {question.correct}.",
            source_passage=_format_sources(question.source_chunks),
        )
    if raw == question.correct:
        return GradeResult(
            score=10.0,
            feedback=f"Correct. {question.explanation}",
            source_passage=_format_sources(question.source_chunks),
        )
    return GradeResult(
        score=0.0,
        feedback=f"Incorrect. Correct answer was {question.correct}) "
                 f"{question.options.get(question.correct, '')}. "
                 f"{question.explanation}",
        source_passage=_format_sources(question.source_chunks),
    )


# ---------------------------------------------------------------------------
# Open-ended grading — LLM with explicit semantic-equivalence rule
# ---------------------------------------------------------------------------

# The system prompt for the grader. Lifted verbatim into DECISIONS.md §2 so any
# changes here should be reflected there.
GRADER_SYSTEM = """You are an exam grader. Score a student's answer to a study-notes question.

GROUND TRUTH: The SOURCE PASSAGE is the only authority. The EXPECTED ANSWER lists the
load-bearing ideas a correct response must convey, but it is reference material —
not a literal string the student must reproduce.

SEMANTIC EQUIVALENCE RULE (critical): Award full credit when the student's wording
differs from the expected answer but communicates the same idea. Synonyms,
paraphrasing, alternative examples, and changes of order all count as equivalent.
Do NOT penalise the student for not using the exact words in the expected answer
or in the source passage. ONLY penalise for missing ideas, factual errors, or
content that contradicts the source.

SCORE (0-10):
  9-10  All load-bearing ideas conveyed; no factual errors.
  6-8   Most ideas conveyed; one notable omission OR a minor factual slip.
  3-5   Partial — at least one load-bearing idea present but significant gaps.
  1-2   Mostly off-target; only tangentially related.
  0     Empty, off-topic, or contradicts the source.

FEEDBACK (one line): "Right: <what was correct>. Missing: <what was omitted>. Wrong: <any factual error>."
Use "—" for any of the three categories that doesn't apply (e.g. "Wrong: —").

Output JSON: {"score": <int 0-10>, "feedback": "..."}"""


def grade_open(question: OpenQuestion, user_answer: str) -> GradeResult:
    raw = (user_answer or "").strip()
    source = _format_sources(question.source_chunks)

    if not raw:
        return GradeResult(
            score=0.0,
            feedback="No answer given.",
            source_passage=source,
        )

    user_msg = f"""QUESTION: {question.question}

SOURCE PASSAGE (ground truth):
{source}

EXPECTED ANSWER (reference for the load-bearing ideas):
{question.expected_answer}

STUDENT ANSWER:
{raw}"""

    data = chat_json(GRADER_SYSTEM, user_msg, temperature=0.0)
    try:
        score = float(data.get("score", 0))
    except (TypeError, ValueError):
        score = 0.0
    score = max(0.0, min(10.0, score))
    feedback = str(data.get("feedback", "")).strip() or "(no feedback)"

    return GradeResult(score=score, feedback=feedback, source_passage=source)


# ---------------------------------------------------------------------------


def _format_sources(chunks: List[Chunk]) -> str:
    if not chunks:
        return "(no source available)"
    return "\n\n".join(c.text for c in chunks)
