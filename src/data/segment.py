"""Bangla sentence segmentation (danda rules).

This is the first-pass scaffold: it splits on Bangla danda ``।`` and common
sentence-ending punctuation. A BNLP/tool-assisted pass is deferred until we
have real corpus text and can audit the failure types.
"""

from __future__ import annotations

import re

_SENT_END_RE = re.compile(r"(?<=[।!?])")


def segment_sentences(text: str) -> list[str]:
    """Split text into sentence-like spans on danda/question/exclamation marks."""
    text = (text or "").strip()
    if not text:
        return []

    spans = [span.strip() for span in _SENT_END_RE.split(text)]
    spans = [s for s in spans if s]

    # A trailing danda produces an empty final span, which we already dropped;
    # if nothing survived (e.g., input was only punctuation), keep the input.
    if not spans:
        return [text]
    return spans
