"""Prompt text. All instructions are in English; only the question varies by language."""
from __future__ import annotations

import string
from typing import Dict, List, Sequence, Tuple

# Instruction formats for the math task. p0 is the primary format; p1 and p2 measure
# sensitivity to the wording of the instruction.
FORMATS: Dict[str, str] = {
    "p0": "Solve the following math problem. Give your final answer as a single number inside \\boxed{{}}.\n\n{preamble}{question}",
    "p1": "{preamble}{question}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
    "p2": "Question: {preamble}{question}\nAnswer with the final number in \\boxed{{}}.",
}


def task_message(question: str, preamble: str = "", fmt: str = "p0") -> str:
    pre = f"{preamble}\n\n" if preamble else ""
    return FORMATS[fmt].format(preamble=pre, question=question.strip())


TRANSLATE_INSTRUCTION = "Translate the following text into English. Output only the translation.\n\n{text}"


def translate_message(text: str) -> str:
    return TRANSLATE_INSTRUCTION.format(text=text.strip())


FREE_LID_INSTRUCTION = ("Which language is the following text written in? "
                        "Answer with the name of the language only.\n\n{text}")


def free_lid_message(text: str) -> str:
    return FREE_LID_INSTRUCTION.format(text=text.strip())


LETTERS = string.ascii_uppercase


def choice_lid_message(text: str, option_names: Sequence[str]) -> Tuple[str, List[str]]:
    """Forced-choice identification prompt; returns (message, letters used)."""
    letters = list(LETTERS[: len(option_names)])
    opts = "\n".join(f"({l}) {n}" for l, n in zip(letters, option_names))
    msg = (f"Which language is the following text written in?\n\nText: {text.strip()}\n\n"
           f"Options:\n{opts}\n\nAnswer with the letter of the correct option.")
    return msg, letters


CHOICE_PREFILL = "Answer: ("
