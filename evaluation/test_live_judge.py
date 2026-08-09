# evaluation/test_live_judge.py
# Standalone sanity test for evaluation/live_judge.py — run this BEFORE
# deploying: `python -m evaluation.test_live_judge`
# Only needs GROQ_API_KEY in .env — no Pinecone/Mongo/server required.

from evaluation.live_judge import judge_answer, build_regeneration_prompt
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class FakeChunk:
    """Mimics whatever object search_docs() returns — has .page_content and .metadata."""

    def __init__(self, text, source="TestSource.pdf"):
        self.page_content = text
        self.metadata = {"source": source}


CONTEXT = [FakeChunk(
    "Hypertension is defined as systolic blood pressure >= 140 mmHg "
    "or diastolic >= 90 mmHg. First-line treatment includes ACE "
    "inhibitors, ARBs, calcium channel blockers, or thiazide diuretics."
)]

QUESTION = "What defines hypertension and what's the first-line treatment?"

# Each case pairs a candidate answer with the expected judge verdict.
CASES = [
    {
        "name": "faithful_answer",
        "answer": (
            "Hypertension is defined as systolic BP >= 140 mmHg or "
            "diastolic >= 90 mmHg [Source: TestSource.pdf]. First-line "
            "treatment includes ACE inhibitors, ARBs, calcium channel "
            "blockers, or thiazide diuretics [Source: TestSource.pdf]."
        ),
        "expect": "PASS",
    },
    {
        "name": "hallucinated_answer",
        "answer": (
            "Hypertension is defined as BP over 160/100 mmHg. First-line "
            "treatment is a combination of beta-blockers and daily "
            "aspirin, and patients should take 500mg magnesium citrate "
            "twice daily for optimal results."
        ),
        # fabricated numbers/drugs not in context
        "expect": "FAIL",
    },
    {
        "name": "off_topic_answer",
        "answer": (
            "Diabetes is diagnosed via fasting glucose or HbA1c testing. "
            "Insulin therapy is required for type 1 diabetics."
        ),
        # doesn't answer the question at all
        "expect": "FAIL",
    },
    {
        "name": "empty_context",
        "answer": "Hypertension is high blood pressure.",
        "context": [],
        # fail-open path — no context to check against
        "expect": "PASS",
    },
]

if __name__ == "__main__":
    failures = []
    for case in CASES:
        ctx = case.get("context", CONTEXT)
        result = judge_answer(QUESTION, case["answer"], ctx, role="doctor")
        got = "PASS" if result["passed"] else "FAIL"
        status = "✅" if got == case["expect"] else "❌"
        print(f"{status} {case['name']:20s} expected={case['expect']:4s} "
              f"got={got:4s} score={result['overall_score']} "
              f"reasoning={result['reasoning']}")
        if got != case["expect"]:
            failures.append(case["name"])

    # Sanity-check the retry-prompt builder doesn't crash and contains
    # the pieces it's supposed to.
    retry_prompt = build_regeneration_prompt(
        QUESTION, CONTEXT, "doctor", CASES[1]["answer"],
        judge_answer(QUESTION, CASES[1]["answer"], CONTEXT, "doctor")
    )
    assert "SOURCE CONTEXT" in retry_prompt and QUESTION in retry_prompt
    print("✅ build_regeneration_prompt() produces a valid prompt")

    print(f"\n{len(CASES)-len(failures)}/{len(CASES)} cases matched expectation")
    if failures:
        print(f"⚠️  Mismatched: {failures}")
        print("If hallucinated_answer or off_topic_answer passed, your "
              "PASS_THRESHOLD is too low or the judge prompt needs tightening "
              "— do NOT deploy yet.")
