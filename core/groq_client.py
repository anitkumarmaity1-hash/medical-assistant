# core/groq_client.py
# One shared Groq client for the whole process (item 5). Previously
# chat_handler.py's generate/expansion functions and evaluation's
# live_judge.py each called `Groq(api_key=...)` fresh on every
# invocation. Pulling this into its own module also avoids a circular
# import between chat/chat_handler.py and evaluation/live_judge.py.
#
# AUDIT FIX (STEP4 item 2): the SAME model used to be used identically
# for generation, retry, expansion/classification, AND the judge — an
# env var override (GROQ_MODEL) made everything one model, even though
# a smaller/faster model for the cheap expansion+classification call,
# and a different model family for the judge (to reduce self-evaluation
# bias vs. the generator scoring its own output), are both standard
# practice. Three independently configurable model slots now exist:
#   GROQ_MODEL            — the main generator (answers, retries)
#   GROQ_EXPANSION_MODEL  — query expansion + medical classification;
#                            defaults to a small/fast model since this
#                            call never needs deep clinical reasoning
#   GROQ_JUDGE_MODEL       — the LLM-as-judge; defaults to the expansion
#                            model (a different, typically smaller model
#                            than the generator) rather than reusing
#                            GROQ_MODEL, so the judge isn't grading its
#                            own homework with the same weights.
# All three fall back sensibly if unset, so a deployment that only sets
# GROQ_MODEL keeps working exactly as before.

import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# llama-3.1-8b-instant is decommissioned on Groq — replaced with its
# GPT-OSS successor. (Both these code-level defaults were already the
# 8B model; only the Colab notebooks defaulted GROQ_MODEL to the 70B
# model — see 01_/02_*.ipynb, now updated to openai/gpt-oss-120b there.
# Set GROQ_MODEL=openai/gpt-oss-120b via env var here too if you want
# the bigger model as the main generator outside of Colab.)
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_EXPANSION_MODEL = os.getenv("GROQ_EXPANSION_MODEL", "openai/gpt-oss-20b")
GROQ_JUDGE_MODEL = os.getenv("GROQ_JUDGE_MODEL", GROQ_EXPANSION_MODEL)

_groq_client = None


def get_groq_client() -> Groq:
    """Returns one shared Groq client for the process lifetime."""
    global _groq_client
    if _groq_client is None:
        _groq_client = Groq(api_key=GROQ_API_KEY)
    return _groq_client