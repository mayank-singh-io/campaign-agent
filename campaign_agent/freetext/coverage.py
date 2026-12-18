"""`python -m campaign_agent.freetext.coverage` (run from the project root): classify every distinct string in the dataset and report UNKNOWN."""
from __future__ import annotations

import collections
import sys
from typing import Any, cast

from ..config import DATASET_DIR
from ..data.store import Store
from .definitions import classify_definition
from .limits import classify_limit


def main() -> int:
    s = Store(DATASET_DIR)
    reasons = sorted({l.reason for l in s._limits})
    defs = sorted({o.measurement_definition for o in s._outcomes if o.measurement_definition})
    by_limit = collections.Counter(classify_limit(t).validity for t in reasons)
    by_def = collections.Counter(classify_definition(t).cls for t in defs)
    print(f"ad_limits.reason: {len(reasons)} distinct strings -> {dict(sorted(by_limit.items()))}")
    print(f"measurement_definition: {len(defs)} distinct strings -> {dict(sorted(by_def.items()))}")
    unknown = [t for t in reasons if classify_limit(t).validity == "UNKNOWN"] + [t for t in defs if classify_definition(t).cls == "UNKNOWN"]
    print(f"unknown: {len(unknown)}")
    for t in unknown:
        print("  ", t[:160])
    return 0 if not unknown else 1


if __name__ == "__main__":
    cast(Any, sys.stdout).reconfigure(encoding="utf-8")
    raise SystemExit(main())
