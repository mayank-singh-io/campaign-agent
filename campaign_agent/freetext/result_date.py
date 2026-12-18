"""The result date a question names for a proposed test ("decide whether both arms can report by January 31").

When the request names its own date, the test fits only if its results settle by that date; the general decision deadline is used otherwise.
"""
from __future__ import annotations

import re
from datetime import date

MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"], 1)}
NAMED = re.compile(r"(?<!\w)(?:report|settle|read out|finish|complete|results?|ready|land|conclude)\w*(?:\s+\w+){0,3}?\s+(?:by|before|no later than|on or before)\s+"
                   r"(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{1,2})(?!\d)", re.I)


def question_result_date(question: str, as_of: str) -> str | None:
    """ISO date named for the test result, in the year of as_of (the next year if that date would be before as_of); None when the question names none."""
    m = NAMED.search(question)
    if not m:
        return None
    start = date.fromisoformat(as_of)
    try:
        d = date(start.year, MONTHS[m.group(1).lower()], int(m.group(2)))
    except ValueError:
        return None
    if d < start:
        d = d.replace(year=start.year + 1)
    return d.isoformat()
