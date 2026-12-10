"""Prompts for the four input/output program induction benchmarks."""
from tasks.benchmarks.cryptography import LEGACY_PROMPT, ICL_INSTRUCTION as CRYPTO_ICL
from tasks.benchmarks.list_functions import PROMPT as LIST_FUNCTIONS_PROMPT, ICL_INSTRUCTION as LIST_ICL
from tasks.benchmarks.instruction_induction import PROMPT as INSTRUCTION_PROMPT, ICL_INSTRUCTION as INSTRUCTION_ICL
from tasks.benchmarks.scan import PROMPT as SCAN_PROMPT, ICL_INSTRUCTION as SCAN_ICL
from tasks.benchmarks.ilp import PROMPT as ILP_PROMPT, ICL_INSTRUCTION as ILP_ICL

PROMPTS = {
    "ilp": ILP_PROMPT,
    "cryptography": LEGACY_PROMPT,
    "list_functions": LIST_FUNCTIONS_PROMPT,
    "instruction_induction": INSTRUCTION_PROMPT,
    "scan": SCAN_PROMPT,
}

REGULARIZATION = """REGULARIZATION
Prefer a concise rule or program that explains all examples. Avoid unnecessary special cases.

"""

# The grounded teacher prompt is built with official annotations and induction-only
# reference coverage. Keep the public constant as the shared policy text.
from tasks.benchmarks.instruction_induction import BASE as INSTRUCTION_ORACLE


ICL_TASKS = {
    "ilp": ILP_ICL,
    "cryptography": CRYPTO_ICL,
    "list_functions": LIST_ICL,
    "instruction_induction": INSTRUCTION_ICL,
    "scan": SCAN_ICL,
}

ICL_PROMPT = """{task}\n{regularization}\nTraining examples (one JSON input => JSON output per line):\n{examples}\n\nPredict the output for each input below, in exactly the same order. Return one JSON array of outputs inside <ans>...</ans>. The outer array must have exactly {count} elements. Do not put prose inside <ans>.\nInputs (one JSON value per line):\n{inputs}\n"""
