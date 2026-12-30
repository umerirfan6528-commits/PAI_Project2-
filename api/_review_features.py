"""Option C for reviews already cleaned by api/preprocessor.py.

Keep this file with the exported model. It needs no database connection.
"""

import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_CONTRACTION = re.compile(r"\b(?:isnt|arent|wasnt|werent|dont|doesnt|didnt)_(?=\w)")
_MODIFIER = re.compile(r"\bnot_(?:very|really|too|at\s+all)\s+([a-z]{2,})\b")


def _join_modifier(match):
    word = match.group(1)
    if word in ENGLISH_STOP_WORDS or word in {"really", "very", "too"}:
        return match.group(0)
    return "not_" + word


def option_c(text):
    """The same contraction and modifier rules as check_negation.py."""
    return _MODIFIER.sub(_join_modifier, _CONTRACTION.sub("not_", text)).lower()
