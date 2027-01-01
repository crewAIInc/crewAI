"""Constants for agent-related modules."""

import re
from typing import Final


FINAL_ANSWER_ACTION: Final[str] = "Final Answer:"
MISSING_ACTION_AFTER_THOUGHT_ERROR_MESSAGE: Final[str] = (
    "I did it wrong. Invalid Format: I missed the 'Action:' after 'Thought:'. I will do right next, and don't use a tool I have already used.\n"
)
MISSING_ACTION_INPUT_AFTER_ACTION_ERROR_MESSAGE: Final[str] = (
    "I did it wrong. Invalid Format: I missed the 'Action Input:' after 'Action:'. I will do right next, and don't use a tool I have already used.\n"
)
FINAL_ANSWER_AND_PARSABLE_ACTION_ERROR_MESSAGE: Final[str] = (
    "I did it wrong. Tried to both perform Action and give a Final Answer at the same time, I must do one or the other"
)
UNABLE_TO_REPAIR_JSON_RESULTS: Final[list[str]] = ['""', "{}"]
# Avoid adjacent quantifiers that can match the same characters (for example
# `\s*\d*\s*` or `\s*(.*?)\s*`): they backtrack catastrophically on long runs
# of whitespace in LLM output. The parser strips the captured groups.
ACTION_INPUT_REGEX: Final[re.Pattern[str]] = re.compile(
    r"Action\s*(?:\d+\s*)?:(.*?)Action\s*(?:\d+\s*)?Input\s*(?:\d+\s*)?:\s*(.*)",
    re.DOTALL,
)
ACTION_REGEX: Final[re.Pattern[str]] = re.compile(
    r"Action\s*(?:\d+\s*)?:\s*(.*?)", re.DOTALL
)
ACTION_INPUT_ONLY_REGEX: Final[re.Pattern[str]] = re.compile(
    r"Action\s*(?:\d+\s*)?Input\s*(?:\d+\s*)?:\s*(.*)", re.DOTALL
)
