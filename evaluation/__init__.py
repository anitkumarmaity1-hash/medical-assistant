# evaluation/__init__.py
# NOTE: the old offline/batch LLM-judge (evaluator.py, run_evaluation.py,
# test_dataset.py, eval_results_*.json) has been removed. The live judge
# in live_judge.py is now wired directly into chat/chat_handler.py's
# chat() pipeline and runs on every request (items 9, 10) — there's no
# longer a separate offline scoring pass to maintain.
from .live_judge import judge_answer, build_regeneration_prompt
