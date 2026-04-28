"""
quiz.py — generate quiz questions grounded in retrieved notes.

Two flavours:
  * `generate_mcqs`     — multiple choice (A/B/C/D), used by /quiz
  * `generate_open`     — short free-text questions,  used by /quiz open

Both functions take a list of (topic, difficulty) pairs, retrieve the most
relevant chunks for each topic via RAG, and ask the LLM to produce one
question per topic at the requested difficulty. The system prompt strongly
constrains the model to use only the supplied context — this is the
"grounding contract" the assignment cares about.

Each returned question carries:
    - topic_num / topic_title   — for performance tracking
    - difficulty                — the level we asked for
    - source_chunks             — the chunks the LLM saw (shown after grading
                                  so the user can verify / re-read)
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any

from rag import VectorStore, retrieve_for_topic, Chunk
from llm import chat_json


# Difficulty ladder used everywhere. See DECISIONS.md §3 for the encoding.
DIFFICULTY_DESCRIPTIONS = {
    "easy":   "Definition recall. Test whether the student remembers a term, fact, or simple statement directly from the notes.",
    "medium": "Understanding and comparison. Require the student to distinguish concepts, restate ideas in their own words, or recognise a non-obvious detail.",
    "hard":   "Application and synthesis. Pose a small scenario or 'why' question that requires combining multiple ideas from the notes to answer.",
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class MCQ:
    topic_num: int
    topic_title: str
    difficulty: str
    question: str
    options: Dict[str, str]      # {"A": "...", "B": "...", "C": "...", "D": "..."}
    correct: str                 # "A" | "B" | "C" | "D"
    explanation: str
    source_chunks: List[Chunk] = field(default_factory=list)


@dataclass
class OpenQuestion:
    topic_num: int
    topic_title: str
    difficulty: str
    question: str
    expected_answer: str
    source_chunks: List[Chunk] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_MCQ_SYSTEM = """You write quiz questions for a student studying from a notes file.

ABSOLUTE RULES (the student is graded against the notes — do not break these):
1. Use ONLY the facts in the supplied CONTEXT block. Do not introduce information
   from your own training data, even if it would be true.
2. Every question must be answerable from the CONTEXT alone, and the correct
   option must be a fact stated in the CONTEXT.
3. The three distractors must be plausible (same topic family) but clearly wrong
   given the CONTEXT. Do not write distractors that are also true statements.
4. The question must reflect the requested DIFFICULTY level.
5. Output strictly the JSON schema described in the user message — no preface,
   no markdown fences."""


_OPEN_SYSTEM = """You write short open-ended quiz questions for a student studying from a notes file.

ABSOLUTE RULES:
1. Use ONLY the facts in the supplied CONTEXT block. No outside knowledge.
2. The question must have a clear, defensible answer derivable from the CONTEXT.
3. Provide an `expected_answer` that captures the load-bearing ideas a correct
   response must contain. This is reference material for the grader, not a
   literal answer the student must reproduce — paraphrasing should still score
   full marks.
4. The question must reflect the requested DIFFICULTY level.
5. Output strictly the JSON schema described in the user message."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _format_context(chunks: List[Chunk]) -> str:
    return "\n\n".join(f"[chunk {c.chunk_id}] {c.text}" for c in chunks)


def _difficulty_block(difficulty: str) -> str:
    desc = DIFFICULTY_DESCRIPTIONS.get(difficulty, DIFFICULTY_DESCRIPTIONS["easy"])
    return f"DIFFICULTY: {difficulty}\n{desc}"


# ---------------------------------------------------------------------------
# MCQ generation (M1)
# ---------------------------------------------------------------------------


def generate_mcqs(
    store: VectorStore,
    topic_difficulty_pairs: List[Tuple[int, str]],
    *,
    chunks_per_question: int = 3,
) -> List[MCQ]:
    """Generate one MCQ per (topic_num, difficulty) pair."""
    results: List[MCQ] = []
    for topic_num, difficulty in topic_difficulty_pairs:
        chunks = retrieve_for_topic(store, topic_num, k=chunks_per_question)
        if not chunks:
            continue
        topic_title = chunks[0].topic_title

        user_msg = f"""Generate ONE multiple-choice question.

TOPIC: {topic_title}
{_difficulty_block(difficulty)}

CONTEXT:
{_format_context(chunks)}

Output JSON exactly in this shape:
{{
  "question": "...",
  "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
  "correct": "A" | "B" | "C" | "D",
  "explanation": "one sentence pointing back to the relevant fact in the CONTEXT"
}}"""

        data = chat_json(_MCQ_SYSTEM, user_msg, temperature=0.5)
        # Defensive parsing — model occasionally varies key shape.
        opts = data.get("options") or {}
        if isinstance(opts, list):
            opts = {chr(ord("A") + i): v for i, v in enumerate(opts)}
        correct = str(data.get("correct", "A")).strip().upper()[:1]
        results.append(MCQ(
            topic_num=topic_num,
            topic_title=topic_title,
            difficulty=difficulty,
            question=str(data.get("question", "")).strip(),
            options={k: str(opts.get(k, "")).strip() for k in ("A", "B", "C", "D")},
            correct=correct if correct in "ABCD" else "A",
            explanation=str(data.get("explanation", "")).strip(),
            source_chunks=chunks,
        ))
    return results


# ---------------------------------------------------------------------------
# Open-ended question generation (M2)
# ---------------------------------------------------------------------------


def generate_open(
    store: VectorStore,
    topic_difficulty_pairs: List[Tuple[int, str]],
    *,
    chunks_per_question: int = 3,
) -> List[OpenQuestion]:
    """Generate one open-ended question per (topic_num, difficulty) pair."""
    results: List[OpenQuestion] = []
    for topic_num, difficulty in topic_difficulty_pairs:
        chunks = retrieve_for_topic(store, topic_num, k=chunks_per_question)
        if not chunks:
            continue
        topic_title = chunks[0].topic_title

        user_msg = f"""Generate ONE open-ended question (1-3 sentence answer expected).

TOPIC: {topic_title}
{_difficulty_block(difficulty)}

CONTEXT:
{_format_context(chunks)}

Output JSON exactly in this shape:
{{
  "question": "...",
  "expected_answer": "the load-bearing ideas a correct answer must include, drawn from the CONTEXT"
}}"""

        data = chat_json(_OPEN_SYSTEM, user_msg, temperature=0.5)
        results.append(OpenQuestion(
            topic_num=topic_num,
            topic_title=topic_title,
            difficulty=difficulty,
            question=str(data.get("question", "")).strip(),
            expected_answer=str(data.get("expected_answer", "")).strip(),
            source_chunks=chunks,
        ))
    return results
