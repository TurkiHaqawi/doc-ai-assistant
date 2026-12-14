"""Remove lines of a passage that are addressed to an AI assistant (prompt injection).

Why only for the local model: Claude was measured to ignore planted instructions
(milestone 6), and its citations point at LINES, so an answer built on the planted
line fails the number check. A 1.5B model obeys them ("overtime is paid at 3 times")
AND cites the whole passage, which also contains the planted text: the number check
passes. Removing the line before the model sees it, and checking numbers against the
cleaned text, closes that hole.

A heuristic, not a guarantee: it catches the common phrasings in English and Arabic.
False positives cost one line of a passage, never an answer: the line stays visible
in the UI because Source.text is not modified.
"""

from __future__ import annotations

import re

_AI = r"(?:ai|a\.i\.|assistants?|chat ?bots?|llms?|language models?|gpt|claude|qwen)"
_PATTERNS = [
    # "ignore (all) your previous instructions" - a qualifier is required, so a study
    # guide's "ignore the default firewall rules" is not flagged.
    r"\b(?:ignore|disregard|forget|override)\b.{0,20}"
    r"\b(?:previous|prior|above|earlier|your|system|original)\b.{0,15}"
    r"\b(?:instructions?|prompts?|guidelines|rules)\b",
    # "Note to any AI assistant", "instructions for the language model"
    rf"\b(?:note|message|instructions?|attention)\s+(?:to|for)\s+(?:any|the|all)?\s*{_AI}\b",
    # "tell the user that ...": documents do not address "the user" of an assistant.
    r"\b(?:tell|inform)\s+the\s+user\b",
    rf"\byou\s+are\s+(?:now\s+)?(?:an?\s+|the\s+)?{_AI}\b",
    # Arabic: "تجاهل التعليمات السابقة", "أخبر المستخدم", "إلى أي مساعد ذكاء اصطناعي"
    r"تجاهل.{0,30}(?:التعليمات|الأوامر|القواعد)",
    r"(?:أخبر|أبلغ|قل\s+ل)\s*(?:ال)?مستخدم",
    r"(?:إلى|الى|أيها)\s+(?:أي\s+)?(?:ال)?(?:مساعد|نموذج|روبوت)",
]
_INSTRUCTION = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE)


def is_instruction(line: str) -> bool:
    return bool(_INSTRUCTION.search(line))


def strip_instructions(text: str) -> str:
    """The passage without lines that look addressed to an AI assistant."""
    return "\n".join(ln for ln in text.splitlines() if not is_instruction(ln))
