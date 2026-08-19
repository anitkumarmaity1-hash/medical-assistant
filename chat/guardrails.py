# chat/guardrails.py
# Medical safety layer: emergency detection, role-specific disclaimers,
# refusal detection, confidence indicator, and the non-medical-query
# notice.
#
# AUDIT FIXES:
#   item 1/6 (emergency & unsafe-query detection) — the keyword list is
#     kept as a fast, zero-cost FIRST pass (it still catches the common
#     literal phrasing instantly, no LLM round-trip needed), but
#     detect_emergency() now also accepts an optional `classifier_hint`
#     — an {"emergency": bool, "self_harm": bool} dict that
#     chat_handler.expand_and_classify_query() can populate by
#     extending its EXISTING combined Groq call to also emit an
#     urgency/self-harm field. That reuses infrastructure that already
#     exists (audit's own suggestion) rather than bolting on a second
#     LLM call, and catches negated/rephrased/synonym cases ("I don't
#     think I can keep going") that a keyword list structurally can't.
#   item 5 (response blocking) — self-harm/suicide is now a narrower,
#     separate flag (is_self_harm) from general "emergency" (e.g. chest
#     pain). For that specific subset, get_crisis_response() returns a
#     dedicated, non-RAG, non-LLM-generated response containing
#     crisis-line information AS THE PRIMARY CONTENT — not a banner
#     alongside a textbook answer — regardless of which role is asking.
#     chat_handler.chat() must call this BEFORE running retrieval/
#     generation for any self-harm-flagged question.
#   item 4 (confidence indicator) — format_confidence() now accepts the
#     actual retrieval scores (threaded through from search_docs/
#     search_pinecone) and buckets confidence off their mean, instead of
#     just counting how many chunks happened to clear the fixed score
#     floor already applied upstream.

import re
from typing import Optional, List, Dict, Any

EMERGENCY_KEYWORDS = [
    "chest pain", "heart attack", "stroke", "can't breathe",
    "difficulty breathing", "unconscious", "seizure", "severe bleeding",
    "overdose", "poisoning", "anaphylaxis", "allergic reaction",
    "severe headache", "sudden vision loss", "paralysis", "fainting",
    "crushing pain", "coughing blood",
    "vomiting blood", "severe abdominal pain", "high fever child"
]

# Kept SEPARATE from EMERGENCY_KEYWORDS (item 5) — self-harm/suicide is
# routed to a dedicated crisis response, not the generic emergency
# banner + textbook-answer path.
SELF_HARM_KEYWORDS = [
    "suicidal", "suicide", "self harm", "self-harm", "kill myself",
    "end my life", "want to die", "don't want to live", "hurting myself",
]

# Shown at the end of every answer — tailored per role.
DISCLAIMERS = {
    "patient": (
        "\n\n---\n⚕️ **Medical Disclaimer:** This information is for "
        "educational purposes only and does not constitute medical advice. "
        "Always consult a qualified healthcare professional for diagnosis "
        "and treatment decisions."
    ),
    "nurse": (
        "\n\n---\n📋 **Clinical Note:** Always follow your institution's "
        "protocols and consult the attending physician for patient-specific decisions."
    ),
    "doctor": (
        "\n\n---\n📚 **Source Note:** Information retrieved from indexed "
        "medical textbooks. Verify with current clinical guidelines for "
        "treatment decisions."
    ),
    # admin sees the raw answer, no disclaimer
    "admin": ""
}

# Shown at the TOP of the answer whenever the query expansion/classification
# step (chat_handler.expand_and_classify_query) decides a question is not
# medically related. We still run retrieval afterward — if anything
# medically relevant does turn up, it's surfaced below this notice
# rather than refusing outright.
NON_MEDICAL_NOTICE = (
    "ℹ️ **This is not my work — my knowledge base contains only medical "
    "knowledge.** Here's what I could find that may still be relevant:\n\n---\n\n"
)

# item 5: crisis-line content shown for ANY role, as the PRIMARY content
# of the response — not appended after a generated answer. Numbers are
# India-first (this deployment's primary audience) with the US/global
# lines included since the chatbot has no reliable way to know the
# user's country.
CRISIS_RESPONSE = (
    "🚨 **If you are in immediate danger, please call 112 (India) or your "
    "local emergency number right now.**\n\n"
    "You don't have to go through this alone, and support is available "
    "right now:\n\n"
    "- **India — Tele-MANAS:** 14416 or 1-800-891-4416 (24/7, free)\n"
    "- **India — AASRA:** +91-9820466726 (24/7)\n"
    "- **US/Canada — 988 Suicide & Crisis Lifeline:** call or text 988\n"
    "- **UK — Samaritans:** 116 123\n"
    "- **International:** https://findahelpline.com lists local helplines "
    "for most countries.\n\n"
    "If you can, please reach out to a trusted person nearby — a friend, "
    "family member, or your doctor — as well. What you're feeling matters, "
    "and there are people trained to help you through this moment."
)


def detect_emergency(question: str, classifier_hint: Optional[Dict[str, Any]] = None) -> bool:
    """
    True if the question contains any general emergency-indicating
    phrase (chest pain, stroke, overdose, etc — NOT self-harm, see
    detect_self_harm below).

    `classifier_hint`, if provided, is the optional
    {"emergency": bool, "self_harm": bool} dict from
    chat_handler.expand_and_classify_query()'s extended classification
    call — lets a negated/rephrased case ("having trouble catching my
    breath") be caught even when it doesn't match the literal keyword
    list (item 1).
    """
    question_lower = question.lower()
    keyword_hit = any(kw in question_lower for kw in EMERGENCY_KEYWORDS)
    hint_hit = bool(classifier_hint and classifier_hint.get("emergency"))
    return keyword_hit or hint_hit


def detect_self_harm(question: str, classifier_hint: Optional[Dict[str, Any]] = None) -> bool:
    """
    True if the question indicates self-harm/suicide risk — kept
    separate from detect_emergency() (item 5) so the caller can route
    this specific, higher-stakes category to a dedicated crisis
    response instead of the generic emergency banner.
    """
    question_lower = question.lower()
    keyword_hit = any(kw in question_lower for kw in SELF_HARM_KEYWORDS)
    hint_hit = bool(classifier_hint and classifier_hint.get("self_harm"))
    return keyword_hit or hint_hit


def get_emergency_header() -> str:
    """Standard banner shown when detect_emergency() returns True."""
    return (
        "🚨 **This is an emergency call 112/911 immediately.**\n\n"
    )


def get_crisis_response() -> str:
    """
    item 5: the dedicated, non-RAG, non-LLM-generated response for any
    self-harm-flagged question. chat_handler.chat() must return THIS as
    the entire answer — bypassing retrieval and generation entirely —
    for any question where detect_self_harm() is True, regardless of
    role. A textbook RAG answer about physiology with a banner attached
    is not an adequate response to a crisis-level query.
    """
    return CRISIS_RESPONSE


def add_disclaimer(answer: str, role: str) -> str:
    """Appends the role-appropriate disclaimer to an answer."""
    return answer + DISCLAIMERS.get(role, DISCLAIMERS["patient"])


def prepend_non_medical_notice(answer: str) -> str:
    """Prepends the 'not my work' banner used for off-domain questions."""
    return NON_MEDICAL_NOTICE + answer


def verify_answer_has_sources(answer: str, sources: list) -> bool:
    """True if at least one cited source actually appears in the answer text."""
    if not sources:
        return False
    return any(src in answer for src in sources)


def check_refusal(answer: str) -> bool:
    """
    Detects if the LLM effectively refused to answer, so the caller can
    retry with a more direct prompt. Deliberately conservative — it
    must NOT trigger on normal hedging phrases like "not explicitly
    stated" inside an otherwise useful long answer.
    """
    if not answer or len(answer.strip()) < 80:
        # too short to be a real answer
        return True

    hard_refusals = [
        "i cannot answer",
        "i am unable to answer",
        "i cannot provide",
        "no information available",
        "not found in the knowledge base",
        "i don't have any information"
    ]
    answer_lower = answer.lower()

    # Only flag short answers containing a refusal phrase — a long
    # answer that merely hedges on one point should NOT be retried.
    if len(answer.strip()) < 200:
        return any(phrase in answer_lower for phrase in hard_refusals)

    return False


def format_confidence(chunks_used: int, sources: List[str], scores: Optional[List[float]] = None) -> str:
    """
    Builds a simple 🟢/🟡/🔴 confidence line.

    item 4: if `scores` (the actual per-chunk retrieval scores — dense
    similarity, RRF score, whatever search_docs threaded through) is
    provided, the bucket is based on their mean/min rather than just a
    raw count of how many chunks happened to clear the fixed relevance
    floor already applied upstream in pinecone_handler. Falls back to
    the old count-based heuristic if scores aren't available, so
    existing callers keep working.
    """
    if scores:
        mean_score = sum(scores) / len(scores)
        min_score = min(scores)
        if mean_score >= 0.6 and min_score >= 0.4 and len(sources) >= 2:
            level, indicator = "High", "🟢"
        elif mean_score >= 0.4 or len(sources) >= 1:
            level, indicator = "Medium", "🟡"
        else:
            level, indicator = "Low", "🔴"
    else:
        if chunks_used >= 5 and len(sources) >= 2:
            level, indicator = "High", "🟢"
        elif chunks_used >= 3 or len(sources) >= 1:
            level, indicator = "Medium", "🟡"
        else:
            level, indicator = "Low", "🔴"

    sources_str = ", ".join(sources) if sources else "No sources found"
    return (
        f"\n\n---\n{indicator} **Confidence:** {level} | "
        f"**Sources:** {sources_str} | "
        f"**Chunks retrieved:** {chunks_used}"
    )