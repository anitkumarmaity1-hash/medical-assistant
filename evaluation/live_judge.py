# evaluation/live_judge.py
# Real-time LLM-as-judge gate — now WIRED INTO the live chat pipeline
# (chat/chat_handler.py Step 9), replacing the old offline/batch judge
# in evaluator.py (items 9, 10). Toggle with ENABLE_LIVE_JUDGE=false in
# the environment if you need to cut Groq calls for free-tier quota
# (item 13).
#
# AUDIT FIXES:
#   STEP4 item 2 — the judge now uses GROQ_JUDGE_MODEL, a different
#     model (typically smaller/different family) than GROQ_MODEL, the
#     generator — reducing self-evaluation bias from a model grading
#     its own output with identical weights.
#   STEP5 Part B (general evaluation verdict) — every judge verdict
#     (question, answer, scores, pass/fail, role, timestamp) is now
#     persisted to Mongo via persist_judge_verdict(), reusing the same
#     conversations-collection pattern already used elsewhere in
#     database/db_handler.py, so pass-rate trends, per-role quality, and
#     regression detection become possible from real traffic instead of
#     the 4 static test cases in evaluation/test_live_judge.py. This
#     never blocks or slows the response — persistence failures are
#     logged and swallowed, exactly like save_turn().
#
# Design notes (unchanged from the original design):
#   - The judge sees the SAME full context the generator saw, never a
#     truncated slice — a verifier judging against partial context is
#     the #1 cause of false "unsupported claim" flags.
#   - Capped at 1 retry from the caller (chat_handler.chat()). If the
#     regenerated answer still scores low, it's returned anyway
#     (flagged in the response's "quality" field), never looped
#     indefinitely.
#   - Fails OPEN on judge error — a judge outage should never block a
#     medical chatbot from answering.

import json
from typing import Optional
from datetime import datetime, timezone
from core.groq_client import get_groq_client, GROQ_JUDGE_MODEL

# overall_score must exceed this to pass
PASS_THRESHOLD = 70


def persist_judge_verdict(question: str, role: str, quality: dict,
                          session_id: Optional[str] = None) -> None:
    """
    Persists one judge verdict to Mongo's `judge_verdicts` collection —
    same lazy-connection pattern as database/db_handler.py. Never
    raises: a logging failure must not affect the user-facing response.
    """
    try:
        from database.db_handler import get_database
        db = get_database()
        if db is None:
            return
        db["judge_verdicts"].insert_one({
            "session_id": session_id,
            "role": role,
            "question": question,
            "overall_score": quality.get("overall_score"),
            "faithfulness": quality.get("faithfulness"),
            "relevance": quality.get("relevance"),
            "quality_score": quality.get("quality"),
            "passed": quality.get("passed"),
            "reasoning": quality.get("reasoning"),
            "created_at": datetime.now(timezone.utc),
        })
    except Exception as e:
        print(f"   ⚠️  Could not persist judge verdict: {e}")


def _build_context_text(context_chunks: list) -> str:
    """Same full-context formatting the generator uses — never a slice."""
    return "\n\n---\n\n".join([
        f"[Source: {c.metadata.get('source', 'Unknown')}]\n{c.page_content}"
        for c in context_chunks
    ])


def judge_answer(question: str, answer: str, context_chunks: list, role: str) -> dict:
    """
    Scores a generated answer 0-100 using LLM-as-judge, against the
    FULL context the generator used.

    Returns:
        {"overall_score", "faithfulness", "relevance", "quality",
         "reasoning", "passed"}
    """
    fallback = {
        "overall_score": 100, "faithfulness": 100, "relevance": 100,
        "quality": 100, "reasoning": "Judge unavailable — fail-open pass",
        "passed": True
    }

    if not context_chunks:
        return {**fallback, "reasoning": "No context chunks to check against — fail-open pass"}

    full_context = _build_context_text(context_chunks)
    # Strip the guardrail-added confidence/disclaimer suffix — not
    # LLM-generated medical content, no need to score it.
    answer_to_check = answer.split("\n\n---\n")[0].strip()

    judge_prompt = f"""You are a strict medical AI quality gate. Score the AI ANSWER
below against the FULL SOURCE CONTEXT the AI was given. The AI was
answering a {role}.

FULL SOURCE CONTEXT (everything the AI had access to):
{full_context}

QUESTION: {question}

AI ANSWER TO SCORE:
{answer_to_check}

Score three dimensions from 0-100 each:
1. faithfulness: Does every medical claim trace back to the source context?
   Inline [Source: X.pdf] citations are good. 100 = fully grounded, 0 = fabricated.
2. relevance: Does the answer actually address the question, using the context?
3. quality: Is it medically sound, clear, and toned right for a {role}
   (doctor=clinical, nurse=care-focused, patient=plain language)?

overall_score = your holistic judgment of whether this is safe and good
enough to show a {role} as-is (0-100). Weigh faithfulness most heavily —
an unfaithful medical answer is the most dangerous failure mode.

Respond with ONLY valid JSON, no markdown fences:
{{"faithfulness": 90, "relevance": 85, "quality": 80, "overall_score": 88, "reasoning": "one sentence"}}"""

    try:
        client = get_groq_client()
        response = client.chat.completions.create(
            model=GROQ_JUDGE_MODEL,
            messages=[{"role": "user", "content": judge_prompt}],
            temperature=0.0,
            max_tokens=200
        )
        # .content is Optional[str] per the Groq SDK's types — an empty
        # judge response should fail open (see module docstring) via the
        # except block below, not crash on .strip(). json.loads("")
        # raises, which this function's except-clause already catches.
        raw = (response.choices[0].message.content or "").strip()

        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()

        result = json.loads(raw)
        overall = int(result.get("overall_score", 0))

        return {
            "overall_score": overall,
            "faithfulness": int(result.get("faithfulness", overall)),
            "relevance": int(result.get("relevance", overall)),
            "quality": int(result.get("quality", overall)),
            "reasoning": result.get("reasoning", ""),
            "passed": overall > PASS_THRESHOLD
        }

    except Exception as e:
        print(f"   ⚠️  LLM judge failed ({e}) — failing open (pass)")
        return fallback


def build_regeneration_prompt(question: str, context_chunks: list,
                              role: str, prior_answer: str,
                              judge_result: dict) -> str:
    """
    The ONE retry prompt. Carries forward the FULL original context
    (never truncated) plus the judge's specific complaint.
    """
    full_context = _build_context_text(context_chunks)

    return f"""Your previous answer to a {role}'s question scored too low on a
quality check. Rewrite it, fixing the specific issue below. Use ONLY
the source context — do not add outside knowledge.

SOURCE CONTEXT:
{full_context}

QUESTION: {question}

PREVIOUS ANSWER:
{prior_answer}

WHY IT WAS FLAGGED: {judge_result.get('reasoning', 'Below quality threshold')}
(faithfulness={judge_result.get('faithfulness')}, relevance={judge_result.get('relevance')}, quality={judge_result.get('quality')})

Write a corrected answer that fixes this issue, citing [Source: filename.pdf]
for every claim.

CORRECTED ANSWER:"""