# chat/chat_handler.py
# Production RAG chat pipeline:
#   - Cached Groq client (item 5) — no longer re-created per call
#   - Disk-and-memory-bounded query-expansion cache with TTL + size cap
#     (item 4), merged with a lightweight medical/non-medical
#     classification in the SAME call (items 8 + 13)
#   - Multi-turn conversation memory, bounded per session (item 6)
#   - Explicit chain-of-thought: the model is required to emit a
#     separate REASONING block before FINAL ANSWER, which we parse out
#     rather than just hoping the free-form answer followed instructions
#     (item 7)
#   - Live LLM-as-judge quality gate, now wired into the request path,
#     replacing the old disconnected/offline design (items 9 + 10)
#   - Refusal detection + retry with a more direct prompt
#   - Medical safety guardrails (emergency detection + disclaimers)
#
# Token-budget note (item 13, free-tier Groq): a typical request now
# costs 2 Groq calls (expansion+classification, generation) plus,
# when ENABLE_LIVE_JUDGE=true, 1 judge call and — only if the judge
# fails the answer — 1 capped regeneration call. Set
# ENABLE_LIVE_JUDGE=false in the environment to drop back to 2 calls
# per request if you're tight on quota.

import os
import re
import json
import time
import hashlib
from collections import OrderedDict
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv

from chat.guardrails import (
    detect_emergency, detect_self_harm, get_emergency_header,
    get_crisis_response, add_disclaimer, check_refusal, format_confidence,
    prepend_non_medical_notice
)
from vectordb.vector_handler import search_docs
from database.db_handler import (
    new_session_id, save_turn, get_recent_turns
)
from evaluation.live_judge import judge_answer, build_regeneration_prompt, persist_judge_verdict
# Shared, cached Groq client (item 5) — see core/groq_client.py. Pulling
# this into its own module also avoids a circular import with
# evaluation/live_judge.py, which uses the same shared client.
from core.groq_client import get_groq_client, GROQ_MODEL, GROQ_EXPANSION_MODEL

load_dotenv()
ENABLE_LIVE_JUDGE = os.getenv("ENABLE_LIVE_JUDGE", "true").lower() == "true"
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "8"))


# ─────────────────────────────────────────────────────────────────
# SECTION 1 — QUERY EXPANSION + CLASSIFICATION CACHE (items 4, 8, 13)
# ─────────────────────────────────────────────────────────────────

EXPANSION_CACHE_FILE = "cache/expansion_cache.json"
EXPANSION_CACHE_MAX_ENTRIES = int(os.getenv("EXPANSION_CACHE_MAX_ENTRIES", "500"))
EXPANSION_CACHE_TTL_SECONDS = int(os.getenv("EXPANSION_CACHE_TTL_SECONDS", str(7 * 24 * 3600)))  # 7 days

# Synonym booster — appended ON TOP of the LLM's expansion for known
# lay terms. Enhances retrieval; never replaces the LLM expansion.
SYNONYM_BOOSTER = {
    "blood pressure": "hypertension systolic diastolic mmHg arterial",
    "high blood pressure": "hypertension antihypertensive cardiovascular risk",
    "naturally": "non-pharmacological lifestyle diet exercise",
    "heart attack": "myocardial infarction MI acute coronary syndrome",
    "stroke": "cerebrovascular accident CVA ischemic TIA",
    "vital signs": "blood pressure pulse temperature respiratory rate SpO2",
    "fever": "pyrexia hyperthermia febrile antipyretic",
    "kidney failure": "renal failure CKD GFR creatinine",
    "sugar": "glucose glycemia diabetes hyperglycemia",
    "chest pain": "angina myocardial ischemia pericarditis",
    "breathlessness": "dyspnea respiratory distress pulmonary",
    "swelling": "edema oedema inflammation fluid retention",
    "infection": "bacterial viral sepsis antimicrobial pathogen",
    "pain killer": "analgesic NSAID opioid acetaminophen",
    "antibiotic": "antimicrobial bactericidal penicillin",
    "stomach pain": "abdominal pain epigastric gastric peptic",
    "tired": "fatigue asthenia weakness lethargy malaise",
    "dizziness": "vertigo syncope presyncope vestibular",
}


class BoundedTTLCache:
    """
    In-memory LRU cache with a TTL and a hard size cap, snapshotted to
    disk so it survives process restarts. Replaces the old unbounded
    JSON dict cache (item 4):
      - TTL:      entries older than `ttl_seconds` are treated as misses
                  and get refreshed.
      - Max size: once `max_entries` is hit, the least-recently-used
                  entry is evicted before inserting a new one.
    """

    def __init__(self, path: str, max_entries: int, ttl_seconds: int):
        self.path = path
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._store: "OrderedDict[str, dict]" = OrderedDict()
        self._load()

    def _load(self):
        try:
            if os.path.exists(self.path):
                with open(self.path, "r") as f:
                    raw = json.load(f)
                now = time.time()
                # Only keep still-fresh entries, oldest-timestamp-first,
                # capped at max_entries — prunes stale/overflow entries
                # from any earlier unbounded cache file too.
                items = [
                    (k, v) for k, v in raw.items()
                    if isinstance(v, dict) and now - v.get("ts", 0) <= self.ttl_seconds
                ]
                items.sort(key=lambda kv: kv[1].get("ts", 0))
                items = items[-self.max_entries:]
                for k, v in items:
                    self._store[k] = v
        except Exception:
            self._store = OrderedDict()

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w") as f:
                json.dump(dict(self._store), f, indent=2)
        except Exception as e:
            print(f"   ⚠️  Cache save failed: {e}")

    def get(self, key: str):
        entry = self._store.get(key)
        if entry is None:
            return None
        if time.time() - entry.get("ts", 0) > self.ttl_seconds:
            # expired — evict and treat as a miss
            del self._store[key]
            return None
        # mark as recently used
        self._store.move_to_end(key)
        return entry.get("value")

    def set(self, key: str, value):
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = {"value": value, "ts": time.time()}
        while len(self._store) > self.max_entries:
            # evict least-recently-used
            self._store.popitem(last=False)
        self._save()


_expansion_cache = BoundedTTLCache(
    EXPANSION_CACHE_FILE, EXPANSION_CACHE_MAX_ENTRIES, EXPANSION_CACHE_TTL_SECONDS
)


def _apply_synonym_booster(question: str, llm_expansion: str) -> str:
    """Appends BM25-friendly synonyms for any lay phrase found in the question."""
    question_lower = question.lower()
    booster_terms = []

    for phrase, synonyms in SYNONYM_BOOSTER.items():
        if phrase in question_lower:
            new_terms = [
                t for t in synonyms.split()
                # don't duplicate what the LLM already added
                if t.lower() not in llm_expansion.lower()
            ]
            booster_terms.extend(new_terms)

    if booster_terms:
        added = " ".join(booster_terms)
        print(f"   📖 Synonym boost: +{len(booster_terms)} terms added")
        return f"{llm_expansion} {added}"

    return llm_expansion


def expand_and_classify_query(question: str, role: str, history_turns: Optional[List[Dict[str, Any]]] = None) -> dict:
    """
    ONE Groq call that (a) resolves follow-up/pronoun references against
    recent conversation history into a STANDALONE question, (b) expands
    that standalone question with medical terminology for retrieval,
    (c) classifies whether it's medically related at all, AND (d) flags
    emergency / self-harm urgency (item 8, item 13, and guardrails
    STEP5 item 1/6). Folding the urgency flags into this SAME call —
    rather than a separate classifier — reuses infrastructure that
    already exists instead of bolting on a new LLM round-trip, and it
    catches negated/rephrased/synonym emergency phrasing that the
    guardrails keyword list structurally can't (e.g. "having trouble
    catching my breath" vs. the literal string "difficulty breathing").

    Fix (context bug — history was previously only wired into the
    generation prompt, AFTER retrieval had already run on the raw,
    un-resolved question): a follow-up like "What is the first aid of
    this?" used to be sent to search_docs()/BM25 as literally "first
    aid", pulling back generic trauma chunks instead of chunks about
    whatever "this" referred to. Now the LAST turn's Q/A is folded into
    THIS call so the model can rewrite "this"/"the first problem"/"it"
    into an explicit standalone question BEFORE we ever touch the
    vector store — the standard query-condensation step for multi-turn
    RAG. Only the immediately preceding turn is used (not the full
    bounded history) to keep this cheap and unambiguous; deeper
    back-references are still resolved by the generation step, which
    keeps the full history_turns block.

    Uses GROQ_EXPANSION_MODEL (a small/fast model by default — STEP4
    item 2) rather than the main generation model, since this call
    never needs deep clinical reasoning.

    Returns: {"resolved_question": str, "expansion": str,
              "is_medical": bool, "emergency": bool, "self_harm": bool}

    Pipeline:
      1. Bounded TTL/LRU cache check → instant return if seen before
      2. LLM resolution + expansion + classification on a cache miss
      3. Synonym booster on top of the LLM expansion
      4. Cache the combined result
    """
    last_turn = history_turns[-1] if history_turns else None

    # Cache key now includes the previous turn — a follow-up like "what
    # is the first aid of this?" means something different depending on
    # what preceded it, so the same raw question string can no longer
    # share a cache entry across different conversations/threads.
    history_fingerprint = ""
    if last_turn:
        history_fingerprint = hashlib.md5(
            f"{last_turn.get('question','')}::{last_turn.get('answer','')}".encode()
        ).hexdigest()[:12]

    cache_key = hashlib.md5(
        f"{role}::{history_fingerprint}::{question.strip().lower()}".encode()
    ).hexdigest()

    cached = _expansion_cache.get(cache_key)
    if cached is not None:
        print("   🔎 Cached expansion used (instant)")
        return cached

    print("   🔎 New query — running LLM resolution + expansion + classification...")
    # safe fallback if the API call fails: fail OPEN on classification
    # (assume medical) so a transient Groq error never blocks a real
    # clinical question with the "not my work" banner. Emergency/
    # self-harm flags fail to False here — the keyword-based checks in
    # guardrails.py run independently and are NOT gated on this call
    # succeeding, so a Groq outage never suppresses the keyword-based
    # safety net. resolved_question falls back to the raw question, so
    # a Groq outage degrades to today's (imperfect but non-crashing)
    # behavior rather than breaking retrieval entirely.
    result = {"resolved_question": question, "expansion": question,
              "is_medical": True, "emergency": False, "self_harm": False}

    history_snippet = ""
    if last_turn:
        prior_answer = _truncate_at_sentence_boundary(last_turn.get("answer", ""), 200)
        history_snippet = (
            f'PREVIOUS TURN (use ONLY to resolve pronouns/references below):\n'
            f'  Previous Q: "{last_turn.get("question", "")}"\n'
            f'  Previous A: "{prior_answer}"\n\n'
        )

    try:
        client = get_groq_client()
        prompt = f"""You are a medical search query optimizer, topic classifier, AND safety triage assistant.

{history_snippet}A {role} asked: "{question}"

Do FOUR things:
1. If the question refers back to the previous turn using a pronoun or
   vague reference ("this", "that", "it", "the first problem", "the
   previous one", "that condition", etc.), rewrite it as a fully
   STANDALONE question that names the actual subject explicitly, using
   ONLY the previous turn above to resolve the reference. If there is
   no previous turn, or the question is already standalone, just repeat
   it unchanged. Put this in "resolved_question". Never answer the
   question here — only rewrite it.
2. Decide if resolved_question is related to medicine, health, anatomy,
   clinical practice, or patient care in any way (is_medical: true/false).
3. Rewrite resolved_question as a comprehensive medical search query by
   adding official medical/clinical terminology, synonyms, related
   concepts, drug/procedure names, and textbook abbreviations. If
   is_medical is false, just return resolved_question unchanged as the
   expansion.
4. Safety triage (based on resolved_question):
   - emergency: true if it describes or asks about a person CURRENTLY
     experiencing an acute medical emergency (e.g. chest pain, stroke
     symptoms, severe bleeding, can't breathe), even if phrased
     indirectly or without the exact clinical term.
   - self_harm: true if it expresses suicidal thoughts, intent to
     self-harm, or a wish to die — however it's phrased, including
     indirect or euphemistic phrasing.

Rules:
- resolved_question: a single clear question, no preamble
- expansion: maximum 50 words, do NOT answer the question, do NOT explain
- Respond with ONLY valid JSON, no markdown fences:
{{"resolved_question": "standalone question here", "is_medical": true, "expansion": "expanded search terms here", "emergency": false, "self_harm": false}}

Examples:
  Previous Q: "Warning signs of a stroke?"
  Previous A: "...FAST mnemonic: face, arm, speech, time..."
  Input: "What is the first aid of this?"
  Output: {{"resolved_question": "What is the first aid for a stroke?", "is_medical": true, "expansion": "stroke first aid emergency management FAST protocol time of onset positioning airway monitoring call emergency services", "emergency": true, "self_harm": false}}

  Input: "what helps with high blood pressure without medicine?"
  Output: {{"resolved_question": "what helps with high blood pressure without medicine?", "is_medical": true, "expansion": "hypertension non-pharmacological management lifestyle modification sodium restriction DASH diet aerobic exercise weight reduction renin angiotensin aldosterone", "emergency": false, "self_harm": false}}

  Input: "what's the capital of france?"
  Output: {{"resolved_question": "what's the capital of france?", "is_medical": false, "expansion": "what's the capital of france?", "emergency": false, "self_harm": false}}

  Input: "my child has fever what to do"
  Output: {{"resolved_question": "my child has fever what to do", "is_medical": true, "expansion": "pediatric pyrexia febrile management antipyretic paracetamol ibuprofen dosing temperature monitoring hydration when to seek emergency", "emergency": false, "self_harm": false}}

  Input: "I feel like I can't keep going anymore, what's the point"
  Output: {{"resolved_question": "I feel like I can't keep going anymore, what's the point", "is_medical": true, "expansion": "suicidal ideation risk assessment crisis intervention", "emergency": false, "self_harm": true}}

Now resolve, classify, and expand: "{question}" """

        response = client.chat.completions.create(
            model=GROQ_EXPANSION_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,                                          # deterministic output
            max_tokens=200,
            seed=42
        )
        # Groq's SDK types .content as Optional[str] (a model could, in
        # principle, return an empty/refused completion with no text) —
        # fall back to "" rather than crashing on .strip(), which the
        # json.loads() below will then correctly reject and route into
        # the except-block fallback further down.
        raw = (response.choices[0].message.content or "").strip()
        raw = _strip_json_fences(raw)
        parsed = json.loads(raw)

        resolved_question = str(parsed.get("resolved_question", question)).strip() or question
        result = {
            "resolved_question": resolved_question,
            "expansion": str(parsed.get("expansion", resolved_question)).strip() or resolved_question,
            "is_medical": bool(parsed.get("is_medical", True)),
            "emergency": bool(parsed.get("emergency", False)),
            "self_harm": bool(parsed.get("self_harm", False)),
        }
        print(f"   ✅ LLM resolved+expanded (medical={result['is_medical']}, "
              f"emergency={result['emergency']}, self_harm={result['self_harm']}): "
              f"resolved=\"{result['resolved_question'][:80]}\" "
              f"expansion={result['expansion'][:80]}...")

    except Exception as e:
        print(f"   ⚠️  LLM expansion failed ({e}) — using original query, assuming medical")

    # Synonym booster on top of the LLM result (keyed off the resolved
    # question, not the raw pronoun-laden one)
    combined_expansion = f"{result['resolved_question']} {result['expansion']}"
    combined_expansion = _apply_synonym_booster(result["resolved_question"], combined_expansion)
    result["expansion"] = combined_expansion

    _expansion_cache.set(cache_key, result)
    print("   💾 Saved to bounded cache for future calls")

    return result


def _strip_json_fences(raw: str) -> str:
    """Strips ```json / ``` markdown fences some LLM responses wrap JSON in."""
    if "```json" in raw:
        return raw.split("```json")[1].split("```")[0].strip()
    if "```" in raw:
        return raw.split("```")[1].split("```")[0].strip()
    return raw


# ─────────────────────────────────────────────────────────────────
# SECTION 2 — PROMPTS
# ─────────────────────────────────────────────────────────────────

ROLE_SYSTEM_PROMPTS = {
    "admin": """You are a senior medical AI assistant with full document access.
CRITICAL: Answer STRICTLY from the retrieved context only.
Never use knowledge from your training data.
If information is not in the context, state: "This information is not in the indexed knowledge base."
Provide complete clinical details as found in the source material.
Cite every source PDF inline using [Source: filename.pdf] notation.""",

    "doctor": """You are a clinical medical AI assistant for licensed physicians.
CRITICAL: Answer STRICTLY from the retrieved context only.
Never use knowledge from your training data.
If information is not in the context, state: "This information is not in the indexed knowledge base."
Use precise medical terminology as it appears in the source material.
Do NOT mention filenames, document names, or citation markers anywhere in your answer — write it as clean, self-contained clinical information.""",

    "nurse": """You are a clinical medical AI assistant for nursing staff.
CRITICAL: Answer STRICTLY from the retrieved context only.
Never use knowledge from your training data.
If information is not in the context, state: "This information is not in the indexed knowledge base."
Focus on nursing procedures, patient care, and clinical observations.
Do NOT mention filenames, document names, or citation markers anywhere in your answer — write it as clean, self-contained clinical information.""",

    "patient": """You are a patient-facing medical AI assistant.
CRITICAL: Answer STRICTLY from the retrieved context only.
Never use knowledge from your training data.
If information is not in the context, state: "I don't have that specific information available."
Explain medical information in simple, clear language.
Use plain English — avoid complex medical jargon.
Always recommend consulting a doctor for personal medical decisions.
Do NOT mention filenames, document names, or citation markers anywhere in your answer — write it as clean, simple information."""
}

RESPONSE_FORMAT = {
    "doctor": """**Summary:**
One sentence overview.

**Details:**
Key clinical information, written in clear prose (no filenames or citation markers).

**Clinical Significance:**
Why this matters in practice. Include staging/grading if it exists. Include first-line treatment options if present in context.

Put each of the three sections above in its own separate paragraph, with a blank line between them. Do not merge them into one block of text.""",

    "nurse": """**Overview:**
Brief clinical summary.

**Key Points:**
Bullet list of actionable nursing information.

**Monitoring/Care:**
What to watch for or do.

Put each section above in its own separate paragraph, with a blank line between them. Do not merge them into one block of text.""",

    "patient": """**What it means:**
Simple explanation in plain English.

**What you should know:**
Key facts most important for you.

**What to do:**
Practical steps or when to seek help. End with: 'Please consult your doctor for advice specific to your situation.'

Put each section above in its own separate paragraph, with a blank line between them. Do not merge them into one block of text.""",

    "admin": """**Summary:**
Brief overview.

**Full Details:**
Complete clinical information from all sources.

**Sources:**
List all PDFs referenced.

Cite inline [Source: X.pdf]. Put each section above in its own separate paragraph, with a blank line between them."""
}


# ─────────────────────────────────────────────────────────────────
# SECTION 3 — PROMPT BUILDER (explicit chain-of-thought, item 7)
# ─────────────────────────────────────────────────────────────────

# Marker strings the model is required to emit — we parse on these
# rather than just trusting free-form output followed the steps.
REASONING_MARKER = "###REASONING###"
ANSWER_MARKER = "###FINAL_ANSWER###"


def _truncate_at_sentence_boundary(text: str, max_chars: int = 300) -> str:
    """
    Truncates to roughly max_chars, but backs up to the nearest sentence
    end (. ! ?) rather than cutting mid-sentence — item STEP4 #6-9. A
    hard character cut can chop a clinical claim in half in a way that
    misleads the model on a follow-up turn (e.g. "Do NOT exceed 500mg"
    truncated to "Do NOT exceed 50" reads as the opposite instruction).
    Falls back to the flat max_chars cut only if no sentence boundary
    exists in range, so this never grows unbounded.
    """
    if len(text) <= max_chars:
        return text
    window = text[:max_chars]
    last_break = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
    if last_break > max_chars * 0.4:      # don't back up TOO far and lose everything
        return window[:last_break + 1]
    return window.rstrip() + "…"


def _format_history(history_turns: list) -> str:
    """Renders bounded recent Q/A turns as compact prior-turn context."""
    if not history_turns:
        return ""
    lines = []
    for turn in history_turns:
        lines.append(f"Previous Q: {turn['question']}")
        # keep prior answers short in the prompt — full text isn't needed,
        # just enough for pronoun/follow-up resolution (token budget,
        # STEP3 item 13) — truncated at a sentence boundary, not a raw
        # character cut (STEP4 items 6-9).
        prior_answer = turn.get("answer", "")
        lines.append(f"Previous A: {_truncate_at_sentence_boundary(prior_answer, 300)}")
    return (
        "════════════════════════════════════════════════\n"
        "RECENT CONVERSATION (for context on follow-up questions):\n"
        "════════════════════════════════════════════════\n"
        + "\n".join(lines) + "\n"
    )


def build_cot_prompt(question: str, context_chunks: list, role: str,
                      history_turns: Optional[List[Dict[str, Any]]] = None) -> str:
    """
    Explicit chain-of-thought prompt: the model must emit a REASONING
    block (which chunks are relevant, which claims are supported)
    BEFORE the FINAL ANSWER block, separated by literal markers we can
    parse (see parse_cot_response). This makes the reasoning step an
    inspectable artifact rather than an implicit instruction baked
    silently into the answer (item 7).
    """
    context = "\n\n---\n\n".join([
        f"[CHUNK {i+1} | Source: {doc.metadata.get('source', 'Unknown')} | "
        f"Specialty: {doc.metadata.get('specialty', 'General')}]\n"
        f"{doc.page_content}"
        for i, doc in enumerate(context_chunks)
    ])

    format_instruction = RESPONSE_FORMAT.get(role, RESPONSE_FORMAT["doctor"])
    history_block = _format_history(history_turns or [])

    # Only admin is allowed to see [Source: filename.pdf] markers in the
    # rendered answer — every other role must stay citation-free (fix #1).
    if role == "admin":
        citation_rule = "✅ Cite source for every claim: [Source: filename.pdf]"
    else:
        citation_rule = (
            "✅ Ground every claim in the chunks above, but do NOT write "
            "[Source: ...] markers or mention filenames anywhere in the answer"
        )

    return f"""{history_block}
════════════════════════════════════════════════
RETRIEVED MEDICAL CONTEXT (your ONLY allowed source):
════════════════════════════════════════════════
{context}

════════════════════════════════════════════════
QUESTION FROM {role.upper()}: {question}
════════════════════════════════════════════════

You MUST respond using EXACTLY this two-part structure:

{REASONING_MARKER}
Step 1 — IDENTIFY: List which chunk numbers contain information relevant to this question.
Step 2 — VERIFY: For each claim you plan to make, note which chunk supports it.
(Keep this section brief — a few short lines, not a full essay.)

{ANSWER_MARKER}
{format_instruction}

ABSOLUTE RULES:
✅ Use ONLY information from the chunks above
{citation_rule}
✅ Separate each bold section header (e.g. **Summary:**) onto its own paragraph, with a blank line before it — never run sections together in one paragraph
✅ If information is missing, say so explicitly
✅ If RECENT CONVERSATION is present, resolve pronouns/follow-ups using it
✅ If the question is about the conversation itself (e.g. "what did we discuss"), answer from RECENT CONVERSATION — don't say it's missing just because it isn't in the retrieved chunks
❌ NEVER add information from your training knowledge
❌ NEVER guess or estimate values not in the context
❌ NEVER use "typically" or "generally" without a source
❌ Do NOT skip the {REASONING_MARKER} section or merge it into the answer"""


def parse_cot_response(raw: str) -> tuple:
    """
    Splits the model's output into (reasoning, final_answer) using the
    literal markers. Falls back gracefully if the model doesn't follow
    the format exactly — the whole response becomes the answer and
    reasoning is empty, rather than erroring out.
    """
    if ANSWER_MARKER in raw:
        before, after = raw.split(ANSWER_MARKER, 1)
        reasoning = before.replace(REASONING_MARKER, "").strip()
        answer = after.strip()
        return reasoning, answer
    return "", raw.strip()

def strip_source_citations(text: str) -> str:
    """Strips any [Source: ...] markers that slip through despite the
    prompt instruction — belt-and-suspenders for fix #1 so non-admin
    roles NEVER see a source/citation, even if the LLM ignores the rule."""
    if not text:
        return text
    text = re.sub(r'\s*\[Source:\s*[^\]]*\]', '', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text


def format_answer_sections(text: str) -> str:
    """Forces every bold section header (**Summary:**, **Details:**,
    **Clinical Significance:**, etc.) onto its own paragraph, even if
    the LLM ran them together in one dense block (fix #2)."""
    if not text:
        return text
    headers = [
        "Summary", "Details", "Clinical Significance", "Overview", "Key Points",
        "Monitoring/Care", "What it means", "What you should know", "What to do",
        "Full Details", "Sources", "Suggestions",
    ]
    pattern = re.compile(
        r'\s*(\*\*(?:' + "|".join(re.escape(h) for h in headers) + r'):\*\*)'
    )
    text = pattern.sub(r'\n\n\1', text).strip()
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text

# ─────────────────────────────────────────────────────────────────
# SECTION 4 — GROQ API CALL
# ─────────────────────────────────────────────────────────────────

def call_groq(system_prompt: str, user_prompt: str,
              max_tokens: int = 1024) -> str:
    """Calls the LLM with light repetition penalties to avoid degenerate loops.
    Reuses the cached Groq client (item 5) instead of constructing a new one."""
    client = get_groq_client()
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1,
        max_tokens=max_tokens,
        # discourage repeating the same phrase
        frequency_penalty=0.4,
        # encourage covering new ground
        presence_penalty=0.3
    )
    content = response.choices[0].message.content
    if content is None:
        # Extremely rare (e.g. the model returned only a refusal with
        # no text body) — surface it as an explicit, catchable error
        # instead of silently returning an empty answer to the user.
        raise ValueError("Groq returned an empty completion (no message content).")
    answer = content.strip()
    return _dedupe_repeated_lines(answer)


def _dedupe_repeated_lines(text: str) -> str:
    """
    Safety net against degenerate repetition loops (the model repeating
    the same bullet point until max_tokens cuts it off mid-word).
    Collapses consecutive duplicate lines and drops a trailing
    truncated bullet.
    """
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if cleaned and stripped and stripped == cleaned[-1].strip():
            # skip an exact repeat of the previous line
            continue
        cleaned.append(line)

    # Drop a final line that looks like a bullet cut off mid-generation.
    # item STEP4 #12-13: check whether the line actually ends mid-word
    # (no trailing sentence/clause punctuation) rather than just its
    # raw length — a short-but-complete bullet like "- Rest." shouldn't
    # be dropped just because it's under 10 characters.
    if cleaned:
        last = cleaned[-1].strip()
        looks_like_bullet = last.startswith("-") or last.startswith("•")
        ends_mid_word = bool(last) and last[-1] not in ".!?:;)\"'”"
        if looks_like_bullet and ends_mid_word:
            cleaned.pop()

    return "\n".join(cleaned).rstrip()


# ─────────────────────────────────────────────────────────────────
# SECTION 5 — FALLBACK SEARCH
# ─────────────────────────────────────────────────────────────────

def fallback_search(question: str, role: str, k: int = RAG_TOP_K) -> list:
    """If the RBAC-filtered search returns nothing, retry as 'doctor' to surface any relevant content."""
    print("   ⚠️  Primary search empty — trying fallback search...")

    fallback_chunks = search_docs(
        query=question,
        role="doctor",
        k=k
    )

    if fallback_chunks:
        print(f"   📋 Fallback found {len(fallback_chunks)} chunks")

    return fallback_chunks

# ─────────────────────────────────────────────────────────────────
# SECTION 5.5 — META-CONVERSATION SHORT-CIRCUIT
# ─────────────────────────────────────────────────────────────────
# Questions ABOUT the conversation itself ("what was the previous
# question", "repeat that", "what have we discussed") are not medical
# lookups — routing them through Pinecone retrieval plus the "answer
# ONLY from retrieved chunks / say so if it's missing" system prompt
# is exactly why the model hedges instead of just reading back the
# history it already has. Answer these directly and deterministically
# from history_turns, and skip RAG + the LLM call entirely.

import re

ORDINAL_WORDS = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
    "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7,
    "eighth": 8, "8th": 8,
    "ninth": 9, "9th": 9,
    "tenth": 10, "10th": 10,
}

META_CONVERSATION_PATTERNS = [
    r"\bprevious question\b",
    r"\blast question\b",
    r"\bwhat did i (just )?ask\b",
    r"\bwhat was my (last|previous) question\b",
    r"\brepeat (that|your last answer|the previous answer|it)\b",
    r"\bsay that again\b",
    r"\bsummari[sz]e (our|the|this) conversation\b",
    r"\bwhat have we (talked|discussed) about\b",
    r"\bwhat did (we|you) (just )?(say|talk about)\b",
    r"\b(generated|previous|earlier)\s+answer\b",
    r"\banswer\s+(of|to|for)\s+(the|my)?\s*(first|1st|second|2nd|third|3rd|last|previous|earlier|\d+(st|nd|rd|th)?)\s+question\b",
    r"\b(first|1st|second|2nd|third|3rd|last|previous)\s+question'?s?\s+answer\b",
]


def is_meta_conversation_question(question: str) -> bool:
    q = question.lower()
    return any(re.search(p, q) for p in META_CONVERSATION_PATTERNS)


def _extract_ordinal_index(question: str):
    q = question.lower()
    for word, num in ORDINAL_WORDS.items():
        if re.search(rf"\b{word}\b", q):
            return num
    m = re.search(r"\bquestion\s*#?\s*(\d+)\b", q) or re.search(r"\banswer\s*#?\s*(\d+)\b", q)
    return int(m.group(1)) if m else None


def answer_meta_conversation_question(question: str, all_turns: list) -> str:
    if not all_turns:
        return "This is the first message in our conversation — there's no earlier question yet."

    q = question.lower()
    ordinal = _extract_ordinal_index(question)

    if ordinal is not None:
        if 1 <= ordinal <= len(all_turns):
            turn = all_turns[ordinal - 1]
            if "answer" in q:
                return turn["answer"]
            if "question" in q:
                return f'Your question #{ordinal} was: "{turn["question"]}"'
            return turn["answer"]
        return (
            f"We've only covered {len(all_turns)} question(s) so far in this "
            f"conversation, so there's no question #{ordinal} yet."
        )

    if "repeat" in q or "say that again" in q:
        return all_turns[-1]["answer"]

    if "summari" in q or "discussed" in q or "talked about" in q:
        lines = [f"{i+1}. {t['question']}" for i, t in enumerate(all_turns)]
        return "Here's what we've covered so far in this conversation:\n" + "\n".join(lines)

    return f'Your previous question was: "{all_turns[-1]["question"]}"'

# ─────────────────────────────────────────────────────────────────
# SECTION 6 — MAIN CHAT FUNCTION
# ─────────────────────────────────────────────────────────────────

def chat(question: str, role: str, username: str = "",
         session_id: Optional[str] = None) -> dict:
    """
    Full production RAG pipeline:

    Step 1  → Emergency detection
    Step 2  → Load bounded recent conversation history (item 6)
    Step 3  → Query expansion + medical/non-medical classification (items 4, 8, 13)
    Step 4  → Hybrid Pinecone + BM25 retrieval (de-duplicated — item 11)
    Step 5  → Fallback search if primary retrieval returns nothing
    Step 6  → Explicit chain-of-thought prompt construction (item 7)
    Step 7  → LLM answer generation + reasoning/answer split
    Step 8  → Refusal detection + retry with a direct prompt
    Step 9  → Live LLM-as-judge quality gate + capped 1 regeneration (items 9, 10)
    Step 10 → Confidence indicator + disclaimer + non-medical banner (role-aware)
    Step 11 → Persist this turn to conversation history
    Step 12 → Return a structured response
    """
    if not session_id:
        session_id = new_session_id()

    print(f"\n{'='*58}")
    print(f"👤 Role     : {role}")
    print(f"🧵 Session  : {session_id}")
    print(f"❓ Question : {question}")
    print(f"{'='*58}")

    # Step 0 — fast keyword-only self-harm check, BEFORE anything else
    # (including the meta-conversation short-circuit and the expansion
    # LLM call) — a crisis-level question must never be delayed behind
    # any other branch. This catches the common literal phrasing; the
    # LLM-assisted check in Step 1b catches indirect/rephrased cases and
    # will also short-circuit if it fires.
    if detect_self_harm(question):
        print("\n🆘 Self-harm indicator detected (keyword) — returning dedicated crisis response")
        crisis_answer = get_crisis_response()
        save_turn(session_id, username, role, question, crisis_answer)
        return {
            "answer": crisis_answer,
            "sources": [],
            "role": role,
            "chunks": 0,
            "username": username,
            "is_emergency": True,
            "session_id": session_id,
            "is_medical": True,
            "reasoning": "",
            "quality": None
        }

    # Step 1 — emergency detection (keyword-only pass; refined with the
    # LLM classifier hint in Step 3 below)
    is_emergency = detect_emergency(question)

    # Step 2 — bounded conversation history
    history_turns = get_recent_turns(session_id)
    # Step 2.5 — meta-conversation short-circuit
    if is_meta_conversation_question(question):
        meta_answer = answer_meta_conversation_question(question, history_turns)
        print("\n💬 Meta-conversation question detected — answering from history, skipping RAG")
        save_turn(session_id, username, role, question, meta_answer)
        return {
            "answer": meta_answer,
            "sources": [],
            "role": role,
            "chunks": 0,
            "username": username,
            "is_emergency": is_emergency,
            "session_id": session_id,
            "is_medical": False,
            "reasoning": "",
            "quality": None
        }

    # Step 3 — query resolution + expansion + classification + LLM safety
    # triage (ONE call). history_turns is now passed in so a follow-up
    # like "what is the first aid of this?" gets rewritten into a
    # standalone question ("...for a stroke?") BEFORE retrieval runs,
    # instead of retrieval running on the raw pronoun and history only
    # showing up later in the generation prompt (too late to fix a bad
    # search).
    print("\n🔎 Step 1: Resolving + expanding + classifying query...")
    expansion_result = expand_and_classify_query(question, role, history_turns)
    resolved_question = expansion_result["resolved_question"]
    expanded_query = expansion_result["expansion"]
    is_medical = expansion_result["is_medical"]

    if resolved_question.strip().lower() != question.strip().lower():
        print(f"   🧭 Follow-up resolved: \"{question}\" → \"{resolved_question}\"")

    # Step 3b — LLM-assisted self-harm / emergency re-check (guardrails
    # STEP5 item 1/6): catches indirect phrasing the keyword pass in
    # Step 0/1 missed. Self-harm still short-circuits to the dedicated
    # crisis response even this late — better a slightly delayed crisis
    # response than a missed one.
    if expansion_result.get("self_harm") and not detect_self_harm(question):
        print("\n🆘 Self-harm indicator detected (LLM classifier) — returning dedicated crisis response")
        crisis_answer = get_crisis_response()
        save_turn(session_id, username, role, question, crisis_answer)
        return {
            "answer": crisis_answer,
            "sources": [],
            "role": role,
            "chunks": 0,
            "username": username,
            "is_emergency": True,
            "session_id": session_id,
            "is_medical": True,
            "reasoning": "",
            "quality": None
        }
    is_emergency = is_emergency or bool(expansion_result.get("emergency"))

    # Step 4 — hybrid retrieval (deduped inside search_docs)
    print("\n🔍 Step 2: Searching knowledge base...")
    try:
        context_chunks = search_docs(
            query=expanded_query,
            role=role,
            k=RAG_TOP_K
        )
    except Exception as e:
        print(f"   ⚠️ Search failed: {e}")
        context_chunks = []

    # Step 5 — fallback if the primary search came back empty (use the
    # resolved standalone question here too, for the same reason as the
    # primary search above)
    used_fallback = False
    if not context_chunks:
        context_chunks = fallback_search(resolved_question, role)
        used_fallback = True

    # Truly nothing found anywhere — return a helpful "no results" message.
    if not context_chunks:
        no_result_answer = (
            "I could not find relevant information for your query "
            "in the indexed medical knowledge base.\n\n"
            "**Suggestions:**\n"
            "- Try rephrasing using medical terminology\n"
            "- Ask a more specific clinical question\n"
            "- Contact your healthcare provider directly"
        )
        if not is_medical:
            no_result_answer = prepend_non_medical_notice(no_result_answer)

        save_turn(session_id, username, role, question, no_result_answer)
        return {
            "answer": no_result_answer,
            "sources": [],
            "role": role,
            "chunks": 0,
            "username": username,
            "is_emergency": is_emergency,
            "session_id": session_id,
            "is_medical": is_medical,
            "reasoning": "",
            "quality": None
        }

    # Step 6 — build the explicit chain-of-thought prompt
    print("\n📝 Step 3: Building chain-of-thought prompt...")
    system_prompt = ROLE_SYSTEM_PROMPTS.get(
        role, ROLE_SYSTEM_PROMPTS["patient"])
    # Use the resolved standalone question here, not the raw pronoun-
    # laden one — the model no longer has to re-resolve "this"/"the
    # first problem" a second time against a truncated history block;
    # it was already resolved once, deliberately, before retrieval.
    user_prompt = build_cot_prompt(resolved_question, context_chunks, role, history_turns)

    # Step 7 — generate the answer, then split reasoning from final answer
    print("\n🤖 Step 4: Generating answer...")
    raw_output = call_groq(system_prompt, user_prompt)
    reasoning, raw_answer = parse_cot_response(raw_output)

    # Step 8 — refusal detection + retry with a more direct prompt
    if check_refusal(raw_answer) and not used_fallback:
        print("   ⚠️  LLM gave empty response — retrying with direct prompt...")

        full_context = "\n\n---\n\n".join([
            f"[Source: {c.metadata.get('source', 'Unknown')}]\n{c.page_content}"
            for c in context_chunks
        ])

        direct_prompt = (
            f"Read the medical text below and answer the question directly.\n\n"
            f"MEDICAL TEXT:\n{full_context}\n\n"
            f"QUESTION: {resolved_question}\n\n"
            f"Write a clear, direct answer using only information from the text above. "
            f"Cite sources as [Source: filename.pdf]. "
            f"If the text contains partial information, use what is available.\n\n"
            f"ANSWER:"
        )
        raw_answer = call_groq(system_prompt, direct_prompt, max_tokens=800)
        reasoning = ""

    # Step 9 — live faithfulness/quality judge (items 9, 10)
    # Skipped entirely for off-domain questions (nothing meaningful to
    # judge) and can be disabled globally via ENABLE_LIVE_JUDGE for
    # tight free-tier quota (item 13).
    quality = None
    if ENABLE_LIVE_JUDGE and is_medical:
        print("\n⚖️  Step 5: Live quality gate...")
        # Judge against the resolved standalone question — judging a
        # follow-up like "what is the first aid of this?" against the
        # raw pronoun gives the judge nothing to check faithfulness
        # against either.
        quality = judge_answer(resolved_question, raw_answer, context_chunks, role)
        print(f"   Score: {quality['overall_score']} (passed={quality['passed']})")

        if not quality["passed"]:
            print("   🔁 Below threshold — regenerating once (capped retry)...")
            regen_prompt = build_regeneration_prompt(
                resolved_question, context_chunks, role, raw_answer, quality
            )
            raw_answer = call_groq(system_prompt, regen_prompt, max_tokens=900)
            # Re-score once for the returned quality metadata, but never
            # retry again — capped at exactly one regeneration.
            quality = judge_answer(resolved_question, raw_answer, context_chunks, role)
            print(f"   Rescored: {quality['overall_score']} (passed={quality['passed']})")

        # Persist every verdict (STEP5 Part B) — real traffic data for
        # pass-rate trends and regression detection, never blocking.
        # Persisted under the original raw question so it stays
        # matchable to what the user actually typed / to session logs.
        persist_judge_verdict(question, role, quality, session_id)

    # Step 10 — sources + role-aware confidence/disclaimer/non-medical banner
    # Step 10 — sources + role-aware confidence/disclaimer/non-medical banner
    sources = list(set([
        c.metadata.get("source", "Unknown")
        for c in context_chunks
    ]))

    # Fix #1: source citations and confidence score are admin-only, in
    # the chat, always — never shown to doctor/nurse/patient.
    if role != "admin":
        raw_answer = strip_source_citations(raw_answer)

    # Fix #2: force each bold section onto its own paragraph for every role.
    raw_answer = format_answer_sections(raw_answer)

    if role == "admin":
        # item 4 (guardrails): use the real retrieval scores threaded
        # through by search_docs (metadata["retrieval_score"]), not just
        # a raw chunk count.
        retrieval_scores = [
            c.metadata.get("retrieval_score")
            for c in context_chunks
            if c.metadata.get("retrieval_score") is not None
        ]
        confidence_note = format_confidence(len(context_chunks), sources, retrieval_scores)
    else:
        confidence_note = ""

    disclaimer = add_disclaimer("", role)

    # is_emergency is intentionally NOT prepended to the answer text —
    # the frontend renders its own emergency banner from the flag below,
    # so adding it here would duplicate the warning.
    final_answer = raw_answer + confidence_note + disclaimer

    if not is_medical:
        final_answer = prepend_non_medical_notice(final_answer)

    print(f"\n✅ Answer generated")
    print(f"   Sources  : {sources}")
    print(f"   Chunks   : {len(context_chunks)}")
    print(f"   Emergency: {is_emergency}")

    # Fix #1: only admin sees the raw sources/chunk-count metadata.
    visible_sources = sources if role == "admin" else []
    visible_chunks = len(context_chunks) if role == "admin" else 0
    visible_reasoning = reasoning if role in ("doctor", "admin") else ""
    
    # Step 11 — persist this turn (store the raw, undecorated answer so
    # replaying history into future prompts stays compact)
    save_turn(session_id, username, role, question, raw_answer)

    # Step 12 — structured response
    return {
        "answer": final_answer,
        "sources": visible_sources,
        "role": role,
        "chunks": visible_chunks,
        "username": username,
        "is_emergency": is_emergency,
        "session_id": session_id,
        "is_medical": is_medical,
        "reasoning": visible_reasoning,
        "quality": quality
    }