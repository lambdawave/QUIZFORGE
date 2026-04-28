"""
main.py — QuizForce REPL.

Run:    python main.py --notes ml_basics.txt

Slash commands:
    /quiz         5 multiple choice questions, adaptive per-topic difficulty
    /quiz open    3 open-ended questions, LLM grading (semantic equivalence)
    /stats        per-topic attempts / avg score / current difficulty
    /plan         personalised study plan via LLM tool calling
    /help         this message
    /quit         exit
"""

import argparse
import json
import os
import random
import shlex
import sys
import textwrap
from typing import List, Tuple

from notes import parse_notes
from rag import build_store, VectorStore
from quiz import generate_mcqs, generate_open, MCQ, OpenQuestion, DIFFICULTY_DESCRIPTIONS
from grader import grade_mcq, grade_open
from performance import Performance, DEFAULT_PERFORMANCE_PATH
from tools import TOOL_DEFINITIONS, make_tool_handlers, validate_plan_topics
from llm import chat_with_tools


WIDTH = 76
RULE = "─" * WIDTH


# ---------------------------------------------------------------------------
# CLI plumbing
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="quizforce")
    p.add_argument("--notes", required=True,
                   help="Path to a notes file (e.g. ml_basics.txt)")
    p.add_argument("--performance", default=DEFAULT_PERFORMANCE_PATH,
                   help=f"Path to the performance state file (default: {DEFAULT_PERFORMANCE_PATH})")
    p.add_argument("--reembed", action="store_true",
                   help="Force re-embedding of notes, ignoring the cache")
    return p.parse_args()


def banner(notes_path: str, n_topics: int, n_chunks: int, perf: Performance):
    print()
    print("╔" + "═" * (WIDTH - 2) + "╗")
    print("║" + " QuizForce — RAG study tool ".center(WIDTH - 2) + "║")
    print("╚" + "═" * (WIDTH - 2) + "╝")
    print(f"Notes:        {notes_path}  ({n_topics} topics, {n_chunks} chunks)")
    total_attempts = sum(t["attempts"] for t in perf.topics.values())
    print(f"Performance:  {perf.path}  ({total_attempts} attempts on record)")
    print("Commands:     /quiz, /quiz open, /stats, /plan, /help, /quit")
    print()


def show_help():
    print(textwrap.dedent("""
        Commands:
          /quiz          Run 5 multiple-choice questions. Difficulty per topic
                         adapts based on your past performance.
          /quiz open     Run 3 open-ended questions. Each is graded 0-10 by
                         an LLM using the source passage as ground truth.
          /stats         Show per-topic attempts, avg score, and difficulty.
          /plan          Ask the LLM to draft a personalised study plan via
                         tool calls (no full data dump in the prompt).
          /help          Show this message.
          /quit          Exit (state is saved automatically).
    """).strip())
    print()


# ---------------------------------------------------------------------------
# Topic selection — picks which topics to quiz on
# ---------------------------------------------------------------------------


def pick_topics(perf: Performance, all_topic_nums: List[int],
                count: int) -> List[Tuple[int, str]]:
    """Return `count` (topic_num, difficulty) pairs.

    Strategy:
      - Prefer weakest topics (lower avg_score wins).
      - Untouched topics get a moderate "exploration" weight so we don't keep
        drilling the same handful.
      - Difficulty is the topic's stored difficulty (from past adaptation).
    """
    # Weight: topics with no history get weight 1.0; otherwise weight is
    # (10 - avg_score)/10 which ranges from ~0 (mastered) to ~1 (struggling).
    weights = []
    for n in all_topic_nums:
        attempts = perf.attempts(n)
        if attempts == 0:
            weights.append(1.0)
        else:
            avg = perf.avg_score(n) or 0.0
            weights.append(max(0.1, (10.0 - avg) / 10.0))

    chosen: List[int] = []
    pool = list(all_topic_nums)
    pool_weights = list(weights)
    for _ in range(min(count, len(pool))):
        idx = random.choices(range(len(pool)), weights=pool_weights, k=1)[0]
        chosen.append(pool.pop(idx))
        pool_weights.pop(idx)

    return [(n, perf.get_difficulty(n)) for n in chosen]


# ---------------------------------------------------------------------------
# /quiz  (M1 + M3)
# ---------------------------------------------------------------------------


def run_quiz_mcq(store: VectorStore, perf: Performance, topic_nums: List[int]):
    plan = pick_topics(perf, topic_nums, count=5)
    print(f"\nGenerating 5 MCQs ({', '.join(t for _, t in plan)} difficulty)...")
    mcqs = generate_mcqs(store, plan)
    if not mcqs:
        print("No questions could be generated.")
        return

    correct_count = 0
    for i, q in enumerate(mcqs, 1):
        print()
        print(RULE)
        print(f"Question {i}/{len(mcqs)}  [Topic: {q.topic_title}]  "
              f"Difficulty: {q.difficulty}")
        print()
        print(_wrap(q.question))
        print()
        for letter in ("A", "B", "C", "D"):
            print(f"  {letter}) {q.options.get(letter, '')}")
        print()

        try:
            ans = input("Your answer (A/B/C/D, or 'quit' to stop): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if ans.lower() in ("quit", "q", "exit"):
            break

        result = grade_mcq(q, ans)
        if result.score >= 10:
            correct_count += 1
            print(f"\n  ✓ {result.feedback}")
        else:
            print(f"\n  ✗ {result.feedback}")

        new_diff = perf.record(q.topic_num, q.topic_title, result.score)
        if new_diff != q.difficulty:
            print(f"  → next time on '{q.topic_title}': difficulty now {new_diff}")
        perf.save()

    print()
    print(RULE)
    print(f"You scored {correct_count}/{len(mcqs)}")


# ---------------------------------------------------------------------------
# /quiz open  (M2 + M3)
# ---------------------------------------------------------------------------


def run_quiz_open(store: VectorStore, perf: Performance, topic_nums: List[int]):
    plan = pick_topics(perf, topic_nums, count=3)
    print(f"\nGenerating 3 open-ended questions ({', '.join(t for _, t in plan)} difficulty)...")
    questions = generate_open(store, plan)
    if not questions:
        print("No questions could be generated.")
        return

    total_score = 0.0
    max_score = 0.0
    for i, q in enumerate(questions, 1):
        print()
        print(RULE)
        print(f"Question {i}/{len(questions)}  [Topic: {q.topic_title}]  "
              f"Difficulty: {q.difficulty}")
        print()
        print(_wrap(q.question))
        print()

        try:
            ans = input("Your answer (or 'quit' to stop): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if ans.lower() in ("quit", "q", "exit"):
            break

        print("\n  Grading...")
        result = grade_open(q, ans)
        total_score += result.score
        max_score += 10.0

        print(f"\n  Score: {result.score:.0f}/10")
        print(f"  Feedback: {result.feedback}")
        print(f"\n  Source passage:")
        print(_indent(result.source_passage, "    "))

        new_diff = perf.record(q.topic_num, q.topic_title, result.score)
        if new_diff != q.difficulty:
            print(f"  → next time on '{q.topic_title}': difficulty now {new_diff}")
        perf.save()

    print()
    print(RULE)
    print(f"Total: {int(round(total_score))}/{int(round(max_score))}")


# ---------------------------------------------------------------------------
# /stats  (M3)
# ---------------------------------------------------------------------------


def run_stats(perf: Performance, topic_outline):
    rows = perf.summary()
    if not rows:
        print("\nNo attempts recorded yet. Run /quiz to get started.\n")
        return

    # Show all known topics, including those with zero attempts (sorted by num).
    by_num = {r["topic_num"]: r for r in rows}
    print()
    print(f"{'#':>2}  {'Topic':<38} {'Attempts':>9} {'Avg':>6} {'Diff':>8}")
    print("-" * WIDTH)
    for entry in topic_outline:
        n = entry["topic_num"]
        r = by_num.get(n)
        if r is None:
            print(f"{n:>2}  {entry['title'][:38]:<38} {'0':>9} {'-':>6} {'easy':>8}")
        else:
            print(f"{n:>2}  {r['title'][:38]:<38} {r['attempts']:>9} "
                  f"{r['avg_score']:>6.2f} {r['difficulty']:>8}")
    print()


# ---------------------------------------------------------------------------
# /plan  (M4)
# ---------------------------------------------------------------------------


PLAN_SYSTEM = """You are a study coach building a personalised plan for a student studying from a notes file.

You have THREE tools available:
  - get_performance_summary()                     : per-topic attempts, avg score, difficulty
  - get_weak_topics(threshold, min_attempts?)     : topics below a score threshold (with min-attempts guard)
  - get_notes_outline()                           : the AUTHORITATIVE list of topics in the notes

WORKFLOW:
  1. Always call get_notes_outline() first to learn which topics exist.
  2. Call get_performance_summary() to see what the student has attempted.
  3. If sparse data (few attempts), recommend broad coverage. If rich data, call
     get_weak_topics(threshold=7.0, min_attempts=2) to identify priorities.
  4. Output the final plan ONLY as JSON in the schema shown below. NO prose
     outside the JSON. No markdown fences.

HARD RULES:
  - Every `topic` you list MUST appear verbatim in get_notes_outline(). Topics
    not in the outline do not exist — do not invent them.
  - Every plan item MUST include the topic_num from the outline.
  - Order items by priority (most important first).

OUTPUT JSON SHAPE:
{
  "plan": [
    {
      "topic_num": <int>,
      "topic": "<exact title from get_notes_outline()>",
      "priority": "high" | "medium" | "low",
      "questions": <int 3-10>,
      "starting_difficulty": "easy" | "medium" | "hard",
      "reason": "one sentence drawn from the data the tools returned"
    }
  ],
  "summary": "one or two sentences explaining the plan as a whole"
}"""


def run_plan(perf: Performance, topic_outline):
    handlers = make_tool_handlers(perf, topic_outline)

    tool_log = []

    def log_tool_call(name, args, result):
        tool_log.append((name, args))
        # Show only the call (not the full result) so the user sees the loop.
        args_str = ", ".join(f"{k}={v}" for k, v in args.items()) if args else ""
        print(f"  [tool] {name}({args_str})")

    user_msg = "Build a personalised study plan for me based on my performance data. Use the tools."

    print("\nGenerating study plan via tool calls...\n")
    raw = chat_with_tools(
        system=PLAN_SYSTEM,
        user=user_msg,
        tools=TOOL_DEFINITIONS,
        tool_handlers=handlers,
        on_tool_call=log_tool_call,
    )

    validation = validate_plan_topics(raw, topic_outline)

    print()
    print(RULE)
    print("YOUR STUDY PLAN")
    print(RULE)

    if validation.get("parse_error"):
        print(f"\n[!] Could not parse plan JSON: {validation['parse_error']}")
        print("\nRaw model output:")
        print(_indent(raw, "  "))
        return

    plan = validation["plan"]
    rejected = validation["rejected"]

    if not plan:
        print("\n(no actionable items)")
    for i, item in enumerate(plan, 1):
        prio = str(item.get("priority", "medium")).upper()
        print(f"\n{i}. [{prio}] {item.get('topic', '?')} (topic {item.get('topic_num')})")
        print(f"    Questions: {item.get('questions', '?')}, "
              f"starting at {item.get('starting_difficulty', '?')}")
        reason = item.get("reason")
        if reason:
            print(f"    Why: {reason}")

    summary = validation["raw"].get("summary") if isinstance(validation["raw"], dict) else None
    if summary:
        print()
        print(_wrap(summary))

    if rejected:
        print()
        print("[!] Rejected as not in notes outline (hallucination guard):")
        for r in rejected:
            print(f"    - {r['reason']}")
    print()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _wrap(text: str) -> str:
    return "\n".join(textwrap.fill(p, width=WIDTH) for p in text.split("\n"))


def _indent(text: str, prefix: str) -> str:
    return "\n".join(prefix + line for line in text.split("\n"))


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def main():
    args = parse_args()

    if not os.path.exists(args.notes):
        sys.exit(f"ERROR: notes file not found: {args.notes}")

    topics = parse_notes(args.notes)
    if not topics:
        sys.exit(f"ERROR: no topic sections found in {args.notes}")

    topic_outline = [{"topic_num": t.number, "title": t.title} for t in topics]
    topic_nums = [t.number for t in topics]
    known_topics = {t.number: t.title for t in topics}

    perf = Performance(path=args.performance, known_topics=known_topics)

    print("\nIndexing notes...")
    store = build_store(args.notes, force_reembed=args.reembed)

    banner(args.notes, n_topics=len(topics), n_chunks=len(store.chunks), perf=perf)

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue

        # Tokenise the slash command + args.
        try:
            parts = shlex.split(line)
        except ValueError:
            parts = line.split()

        cmd = parts[0].lower()
        rest = parts[1:]

        if cmd in ("/quit", "/exit", "/q"):
            break
        if cmd == "/help":
            show_help()
            continue
        if cmd == "/stats":
            run_stats(perf, topic_outline)
            continue
        if cmd == "/plan":
            try:
                run_plan(perf, topic_outline)
            except Exception as e:
                print(f"\n[!] /plan failed: {e}")
            continue
        if cmd == "/quiz":
            try:
                if rest and rest[0].lower() == "open":
                    run_quiz_open(store, perf, topic_nums)
                else:
                    run_quiz_mcq(store, perf, topic_nums)
            except Exception as e:
                print(f"\n[!] /quiz failed: {e}")
            continue

        print(f"Unknown command: {cmd}.  Type /help.")

    perf.save()
    print("State saved.  Goodbye.")


if __name__ == "__main__":
    main()
