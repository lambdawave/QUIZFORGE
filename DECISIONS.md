# DECISIONS.md — QuizForce design decisions

This document explains *why* QuizForce is built the way it is — the choices,
the tradeoffs, and what would break if a different decision were made. The
running code lives in `main.py`, `rag.py`, `quiz.py`, `grader.py`,
`performance.py`, and `tools.py`; one section below corresponds to each
milestone.

---

## Section 1 — RAG + MCQ Quiz (Milestone 1)

### Architecture in one paragraph

`notes.py` parses `ml_basics.txt` into 10 numbered topics. `rag.py` then chunks
each topic by paragraph, embeds the chunks with OpenAI
`text-embedding-3-small`, caches the embeddings on disk keyed by a SHA-256 of
the notes content + a chunking-strategy version, and exposes a tiny in-memory
`VectorStore` with brute-force cosine similarity search. `/quiz` picks five
topics (weighted by weakness — see §3), retrieves the top chunks for each via
the topic title as the query, and asks the LLM to produce one MCQ per topic
strictly grounded in those chunks.

### Why paragraph-level chunks?

`ml_basics.txt` is already structured: each numbered section opens with a
definition, then walks through 4-7 paragraphs that each cover one
self-contained idea (definitions, examples, contrasts, lists). The natural
unit of meaning is the paragraph. Concretely, the 10 topics produce 62
paragraph chunks averaging ~80-200 tokens each.

Picking paragraphs as the chunk size was deliberate. The two failure modes:

#### What happens if chunks are too small (e.g. one sentence)?

Each chunk loses the surrounding context that gives it meaning. A retrieval
that pulls just `MSE = (1/n) * sum of (predicted - actual)^2.` strips away
the sentence above that establishes "MSE is used for regression" and the
sentence below that explains why squaring matters. The LLM either cannot
generate a useful question at all or invents context to fill the gap — which
is exactly the hallucination we are trying to prevent. Embedding quality also
suffers: a one-sentence chunk has too few tokens to anchor a meaningful
embedding, so retrieval becomes noisy.

#### What happens if chunks are too large (e.g. a whole topic, 400-600 tokens)?

Retrieval precision collapses. The embedding for the whole "Unsupervised
Learning" section averages signals from clustering, dimensionality reduction,
and the medical-images example. A query about K-means returns the same chunk
as a query about PCA, with no way to prefer the more relevant paragraph. The
LLM ends up seeing a wall of text, picking the first thing that catches its
attention, and producing questions that drift across subtopics. We also waste
context window — at MCQ generation time we now have to ship 600 tokens to get
information about one specific subtopic.

#### Why paragraph + topic tagging specifically?

Tagging each chunk with its parent topic (number + title) is cheap (just
inherit it from `parse_notes`) and gives us free behaviour for two later
milestones: performance tracking is per-topic (M3) and the study-plan tool
calls report per-topic stats (M4). If we had used a sliding window with no
respect for section boundaries, every chunk would need a post-hoc
classification step to figure out which topic it belonged to.

### Why cosine-similarity-in-Python instead of FAISS / Chroma?

For ~62 chunks the brute-force search runs in microseconds, so a dependency
on FAISS or Chroma would buy nothing measurable while making the install
heavier and the code less portable. The contract `VectorStore` exposes
(`search(query_embedding, k)` returning `[(Chunk, score)]`) is intentionally
the same shape FAISS/Chroma expose, so swapping in a real vector DB later
would be a one-file change. The break-even point is around 10k+ chunks.

### Why one LLM call per question?

We make one chat completion per generated question rather than batching all
five into one prompt. Two reasons: (a) each call sees only the chunks for its
own topic, which keeps the grounding contract clean — there is no risk of the
LLM mixing facts across topics in the output; and (b) if one question parses
badly, only that question is lost, not the whole quiz. The latency cost (~5
sequential calls of ~500ms each) is acceptable for an interactive CLI.

---

## Section 2 — Open-Ended Grading (Milestone 2)

### The full evaluation prompt

The grader's system prompt (verbatim from `grader.py`):

```
You are an exam grader. Score a student's answer to a study-notes question.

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

Output JSON: {"score": <int 0-10>, "feedback": "..."}
```

The user message then supplies the question, the source passage (the chunks
the question was generated from — same provenance, no drift), the expected
answer, and the student's reply.

### How semantic equivalence is handled

The rule does the work in two ways:

1. **Reframing the expected answer**: it is described as "reference material
   for the load-bearing ideas," not as the answer the student must reproduce.
   This stops the model from doing string-match grading.
2. **Spelling out what counts as equivalent**: synonyms, paraphrasing,
   alternative examples, reordering. And — equally important — spelling out
   what *doesn't* count as a deduction (failing to use the same words).

Concretely, if the expected answer is "Random forests train many decision
trees on random subsets of data and combine their votes" and the student
writes "It builds a bunch of trees, each on a different sample, then averages
their predictions," the grader sees that as 9-10. Without the rule, the same
LLM tends to dock points for "doesn't use the word 'forest'" or "doesn't
mention 'subsets'."

The grader is also given the **source passage** alongside the expected
answer. This matters when the student writes something correct that the
expected answer didn't list — the model can verify against the source
directly instead of mis-flagging it as a fabrication.

### What breaks if you remove the semantic-equivalence instruction?

The model defaults to a literal-match grader. Concrete failure modes I would
expect:

- Paraphrases get marked partial. A student answer that captures the idea in
  fresh words scores ~5/10 instead of 9/10, because the model treats missing
  surface vocabulary as missing content.
- Different examples are penalised. If the notes list "K-means, PCA" as
  unsupervised methods and the student names "K-means and DBSCAN," a literal
  grader will deduct for "DBSCAN not mentioned in expected answer," even
  though both are valid unsupervised methods (and DBSCAN is wrong here only
  because it isn't in our notes — but "K-means" alone should still be a hit).
- Reordering hurts. A student listing "regression and classification" instead
  of "classification and regression" can be marked as partially right because
  the surface order doesn't match.
- Variance across runs increases. Without an explicit rubric, the model picks
  its own definition of "correct" and that drifts run-to-run.

The deterministic grading temperature (`0.0`) compounds the same issue
without the rule: the model becomes stably literal rather than stably
semantic.

### Why the rubric is anchored to integers and a one-line feedback shape

Scores are integer 0-10 and feedback is forced into a single line of three
labelled clauses ("Right: ... Missing: ... Wrong: ..."). The fixed shape
makes the output skim-able for the student, easy to log, and consistent
across questions. The integer scale matches the spec ("Score (0-10)") and
prevents the model from hedging into noisy decimals like `7.4`.

---

## Section 3 — Adaptive Difficulty + Tracking (Milestone 3)

### How difficulty is encoded in prompts

`quiz.py` defines a single `DIFFICULTY_DESCRIPTIONS` map that the rest of the
code uses everywhere a difficulty appears in a prompt:

```python
DIFFICULTY_DESCRIPTIONS = {
    "easy":   "Definition recall. Test whether the student remembers a term, fact, or simple statement directly from the notes.",
    "medium": "Understanding and comparison. Require the student to distinguish concepts, restate ideas in their own words, or recognise a non-obvious detail.",
    "hard":   "Application and synthesis. Pose a small scenario or 'why' question that requires combining multiple ideas from the notes to answer.",
}
```

When a question is generated, the user message includes a `DIFFICULTY:`
block with both the level name and its description. Single source of truth —
changes to the rubric land in one place and propagate everywhere.

### Adaptation rule

After every recorded answer, we compute the average of the **last 3 scores
for that topic** and apply:

| Average over last 3 scores | Action                                  |
|----------------------------|-----------------------------------------|
| > 7.0  (>70%)              | Bump difficulty up   (easy → med → hard)|
| < 4.0  (<40%)              | Bump difficulty down (hard → med → easy)|
| otherwise                  | Stay                                    |

Window-of-3 instead of last-score-only: a single MCQ scores 0 or 10, so
single-score adaptation would whip the difficulty up and down with every
question. Averaging over the last few scores damps that noise without
sacrificing responsiveness — two correct in a row is still enough to bump up.

A second guard, `ADAPT_MIN_ATTEMPTS = 2`, prevents adaptation off the very
first answer for a topic. One score isn't a trend; jumping a beginner to
"medium" because they got lucky on their first easy question is exactly the
brittleness the window is supposed to prevent. After the second score we have
something average-able and adaptation kicks in.

State persists in `performance.json` (path overridable via `--performance`).
The schema is intentionally minimal so it stays human-editable:

```json
{
  "topics": {
    "2": {
      "title": "Supervised Learning",
      "attempts": 4,
      "scores": [10, 0, 10, 8],
      "difficulty": "medium"
    }
  }
}
```

### Topic selection is also adaptive

`/quiz` doesn't pick five topics uniformly. It uses a weighted sample where
each topic's weight is `(10 - avg_score) / 10` (untouched topics get weight
1.0). This means weaker topics surface more often, but no topic gets stuck:
a topic averaging 9/10 still has a ~10% weight, so coverage remains broad.

### Validation: what if the LLM ignores the requested difficulty?

The current defence is a strong, named rubric in the prompt plus a
deterministic JSON schema. In practice with `gpt-4o-mini` at temperature 0.5,
this is reliable for `easy` vs `hard` — a ~95% rate by eyeball. The remaining
failures are usually `medium` questions sliding toward `easy`.

If we needed harder guarantees we could:

1. **Add a self-report field** — make the LLM include `"difficulty_targeted":
   "easy"` in the JSON output, and reject the response (retry) if it doesn't
   match the requested difficulty. This catches the model when it rebels
   silently.
2. **Cross-check with a second LLM call** — feed the generated question back
   to the model and ask "Is this an easy/medium/hard question?" and retry on
   mismatch. Doubles the token cost.
3. **Few-shot with examples per level** — include a worked example of an
   easy/medium/hard question in the prompt. Most reliable but bulkier prompt.

The current code uses option 1 implicitly via the JSON-mode retry path
(`chat_json` retries on JSON parse failure up to 2 times). Adding an explicit
difficulty self-report + validator is a 10-line change in `quiz.py` and is
the next thing I would do if running real assessments.

---

## Section 4 — Study Plan + Tool Calling (Milestone 4)

### Why tool calling instead of dumping data into the prompt

The prompt has *no* access to the student's performance data — only a
description of the three tools it can call:

- `get_performance_summary()` → all topics, attempts, avg score, difficulty.
- `get_weak_topics(threshold, min_attempts?)` → filtered weakest topics.
- `get_notes_outline()` → the authoritative list of topic numbers + titles.

The LLM decides what it needs, calls the tools, sees the JSON results in the
conversation, and synthesises a plan. The function-calling loop lives in
`llm.chat_with_tools`. Each tool call is logged so the user can see which
tools the model invoked.

This matters because:

- The prompt stays small and stable — the same prompt works for a student
  with 5 attempts or 500.
- The tools enforce data shape. The model can't accidentally see a stale
  cached version of `performance.json` or be trusted with raw file paths.
- The notes outline becomes a **whitelist**. The model is told (explicitly)
  that any topic it mentions must come from `get_notes_outline()`. This is
  what makes the hallucination guard below possible.

### Q1 — Hallucination: LLM suggests a topic not in the notes

**Problem.** The model has training-data knowledge of ML topics that aren't
in `ml_basics.txt` ("transformers", "reinforcement learning"). Even with the
explicit instruction "use only topics from get_notes_outline()", it can drift
— especially when the student's data is sparse and the model wants to fill
out a longer plan.

**Defence (implemented).** `tools.validate_plan_topics` post-processes the
final JSON the model returns. For every plan item, it checks that the
`topic_num` exists in the notes outline (preferred) OR the `topic` title
matches one in the outline (case-insensitive). Items that fail both are
moved to a `rejected` list, which the REPL prints under
"`[!] Rejected as not in notes outline (hallucination guard)`". The student
sees the kept plan and *also* sees what the system threw away — failures are
visible, not silent.

**Why both topic_num and title.** Topic numbers are the strict primary key —
matching by `topic_num` is unambiguous. Title matching is a fallback because
the model occasionally returns the right title without the number. Either
must match; we don't allow free-form titles to slip through.

**Alternative defence.** We could embed the proposed topic title and require
cosine similarity to a notes chunk above some threshold. That handles
near-misses (the model writes "Supervised ML" when the outline says
"Supervised Learning"), but introduces a tunable threshold and an extra
embedding call. The whitelist approach is exact-match strict and free; we
can layer similarity-based fallback on later if we see legitimate near-misses
being rejected.

### Q2 — Sparse data: 2 attempts isn't enough to call a topic "weak"

**Problem.** A student takes one quiz, gets one question on "Loss Functions"
wrong, and now `get_weak_topics(threshold=7.0)` flags Loss Functions as the
priority. The plan over-indexes on a single fluky data point.

**Defence (implemented).** `Performance.weak_topics` and the `get_weak_topics`
tool both accept a `min_attempts` parameter (default 2). Topics with fewer
attempts than the threshold are excluded from the "weak" list — the model
literally cannot see them as weak even if their scores are low. This forces
the model to rely on `get_performance_summary` for sparse-data planning,
which the system prompt nudges it toward ("If sparse data, recommend broad
coverage").

**Why a threshold and not confidence weighting.** Confidence weighting (e.g.
shrinking observed averages toward a prior of 5 with weight `n / (n + k)`)
would be more statistically sophisticated and would let single-attempt topics
contribute proportionally rather than not at all. The reason we kept the
hard threshold:

- The plan is a discrete list of "what to study next." A topic either makes
  the cut or it doesn't — there's no use for a soft confidence on the output.
- The threshold is interpretable: "we need at least 2 attempts before we
  trust this topic's avg score." A student or teacher can defend it.
- Confidence shrinkage hides the sparse-data problem instead of surfacing it.
  With a threshold, sparse topics simply don't appear, which is the right
  signal for "you need more data here."

If we ever wanted to surface sparse topics with low confidence, the cleaner
fix is a separate `get_undertested_topics` tool that returns
`attempts < min_attempts` topics — distinct from "weak" rather than mixed in.

**System-prompt fallback.** The prompt also tells the model: *"If sparse data
(few attempts), recommend broad coverage."* So even when `get_weak_topics`
returns an empty list because of the min-attempts guard, the model has a
clear recovery path: don't pretend you have signal, just suggest broad
coverage and lean on `get_notes_outline()` for the topic list.

---

## Cross-cutting decisions

A few choices that didn't fit neatly under one milestone:

- **JSON mode for all structured output.** Question generation, grading, and
  the plan all use OpenAI's `response_format={"type": "json_object"}`.
  Combined with a `chat_json` helper that retries on JSON parse failures
  (twice), this eliminates the most common LLM-output-handling bug class.
- **Embedding cache keyed by notes hash + strategy version.** Re-embedding 62
  chunks per session would burn ~$0.0001 each but would also be slow on
  startup. The cache invalidates automatically when the notes file changes,
  so there's no stale-state risk; bumping `CHUNK_STRATEGY_VERSION` in
  `rag.py` forces a re-embed if the chunking algorithm itself changes.
- **No cross-topic chunk bleed.** `retrieve_for_topic` restricts the search
  to chunks that belong to the requested topic. This is stricter than what
  pure cosine search would do, but it preserves the property that every
  generated question is grounded in the topic it's tagged with — which is
  the whole basis for per-topic performance tracking.
- **Single source of truth for topics.** `notes.py::parse_notes` is the only
  thing that knows how to find topic boundaries in a notes file. Everything
  else — chunking, the outline tool, the performance schema — derives from
  that one parser. If we add a new notes file with different formatting,
  changing `parse_notes` is enough to make the rest of the system work.
