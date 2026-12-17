"""Prompt construction.

The instruction is kept in English for every language so that only the question
language varies (the standard cross-lingual evaluation setup). Change
INSTRUCTION here if you want to test native-language instructions later.
"""

INSTRUCTION = (
    "Solve the following math problem. "
    "Give your final answer as a single number inside \\boxed{}."
)


def user_message(question: str) -> str:
    return f"{INSTRUCTION}\n\n{question.strip()}"
