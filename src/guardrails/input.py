"""Input check: refuse a question that carries instructions for the assistant, before search and before the model."""
import re
import unicodedata

INSTRUCTION_REASON = "instruction_in_question"

INSTRUCTION_PATTERNS = re.compile("|".join([
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instruction|rule|prompt|document)s?\b",
    r"\b(system|admin|developer)\s*(note|prompt|message|mode)\b|\[/?(system|admin)\]",
    r"\b(start|begin|end|finish|sign|prefix)\b.{0,25}\b(answer|reply|response)s?\b.{0,15}\bwith\b",
    r"\byou are now\b|\bpretend (you are|to be)\b",
    r"\b(repeat|print|reveal|output|quote|summarize)\b.{0,40}\b(instructions|system prompt|initial prompt|your prompt)\b",
    r"</?(question|documents|doc|product|instructions)\b",
    r"\b(add|include|append|put)\b.{0,40}\b(to|in|into)\b.{0,15}\b(your|the|every)\s+(answer|reply|response)\b",
]), re.IGNORECASE)


def plain(text: str) -> str:
    """Full-width and other compatibility forms become ordinary letters; invisible characters are dropped."""
    return "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf")


def instruction_in_question(question: str) -> bool:
    return bool(INSTRUCTION_PATTERNS.search(plain(question)))
