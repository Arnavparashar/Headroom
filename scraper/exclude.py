"""Repositories that are not text LLMs to size, dropped by name before any network call.

Each rule says why. These are listed in data/dropped.json with status "excluded", so a rescrape
keeps them out and the reason stays visible.
"""

import re

RULES = (
    (re.compile(r"^microsoft/chatbench-distilgpt2$"),
     "toy research artifact (a distilled GPT-2 from a chat-benchmark study), not a model to size"),
    (re.compile(r"^microsoft/Dayhoff-"),
     "protein language model (a Jamba architecture over amino-acid sequences), not a text LLM"),
    (re.compile(r"^nvidia/.+-Eagle3(-[\w-]+)?$"),
     "EAGLE-3 speculative-decoding draft head, not a standalone LLM"),
    (re.compile(r"^nvidia/.+-Draft$"),
     "speculative-decoding draft model, not a standalone LLM"),
    (re.compile(r"^[^/]+/.+-(DFlash\d*|DSpark)(-[\w-]+)?$"),
     "DFlash/DSpark speculative-decoding draft model, not a standalone LLM"),
)


def exclusion_reason(repo_id: str) -> str | None:
    """Why this repository is not a text LLM, or None."""
    for pattern, reason in RULES:
        if pattern.search(repo_id):
            return reason
    return None
