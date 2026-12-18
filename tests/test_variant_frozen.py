"""The main agent-v8 prompt and tool declarations are frozen: every recorded model answer is keyed by them. The plan-first experiment has its own."""
import hashlib
import json

from campaign_agent.agent.loop import MAIN, PLAN_FIRST
from campaign_agent.tools import TOOL_DECLARATIONS

PROMPT_SHA256 = "de03a5cf417ab34eafc094cc6b5c0522932fa737039ca79223421316bee6e790"
DECLARATIONS_SHA256 = "61f376561850cdee9e2bcd246057c1438902197c54930d499d2a0519bbcd6105"


def test_main_prompt_and_tools_are_byte_identical_to_agent_v8():
    # The repository stores the prompt with LF. A Windows checkout with core.autocrlf may turn it into CRLF; the loop reads it as text (CRLF becomes LF), so the model input is the same. Hash the LF form.
    assert hashlib.sha256(MAIN.prompt_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PROMPT_SHA256
    assert hashlib.sha256(json.dumps(TOOL_DECLARATIONS, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest() == DECLARATIONS_SHA256
    assert MAIN.version == "agent-v8" and not MAIN.hard_only


def test_plan_first_has_its_own_prompt_version_and_no_baseline_tool():
    names = [d["name"] for d in PLAN_FIRST.tools]
    assert "get_baseline_plan" not in names and "submit_plan" in names and len(names) == len(TOOL_DECLARATIONS) - 1
    assert PLAN_FIRST.version != MAIN.version and PLAN_FIRST.hard_only
    text = PLAN_FIRST.prompt_path.read_text(encoding="utf-8")
    assert "get_baseline_plan" not in text and "deviation_quote" not in text
