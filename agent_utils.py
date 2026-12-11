"""Helper functions for the Kurinji support agent.
Written by the previous developer. 6 bugs were fixed; each fix is explained next to the code.
AI-assisted (Claude): the bug fixes and their comments."""
import json
import re


def parse_tool_call(text):
    """Read a tool call that a model wrote as text, for example:
    Action: {"name": "get_order", "arguments": {"order_id": "KTS1004"}}
    (it may be inside ```json fences).
    Return (name, arguments), or None if the text has no JSON object."""
    start = text.find("{")
    if start == -1 or "}" not in text:
        return None
    # Bug 1: text.find("}") stopped at the first "}", which only closes the inner "arguments"
    # object, so the JSON was cut off and json.loads raised JSONDecodeError.
    # Fix: raw_decode reads one complete object and ignores any text after it.
    data, _ = json.JSONDecoder().raw_decode(text[start:])
    return data["name"], data.get("arguments", {})


def trim_history(messages, max_messages):
    """Keep the system message (always messages[0]) plus the newest
    messages - max_messages in total."""
    # Bug 2: messages[-max_messages:] kept only the newest messages, so a long chat lost the
    # system message (the agent's rules).
    # Fix: always keep messages[0] and fill the other max_messages - 1 places with the newest ones.
    start = max(1, len(messages) - (max_messages - 1))
    return messages[:1] + messages[start:]


def should_stop(step, max_steps, response):
    """True when the agent must stop: the response has no tool calls
    (key missing or list empty), or step has reached max_steps."""
    # Bug 3: response["tool_calls"] raised KeyError when the model left the key out.
    # Fix: .get() returns None when the key is missing, and that counts as "no tool calls".
    if not response.get("tool_calls"):
        return True
    # Bug 4: "step > max_steps" was False at step 6 of 6, so the agent ran one step too many.
    # Fix: >= stops as soon as the limit is reached.
    return step >= max_steps


def is_repeated_call(previous, current):
    """True if current calls the same tool with the same arguments
    as previous. previous may be None."""
    if previous is None:
        return False
    # Bug 5: only the tool names were compared, so looking up two different orders was
    # wrongly reported as a repeated call.
    # Fix: the arguments must be the same too.
    return (previous["name"] == current["name"]
            and previous.get("arguments", {}) == current.get("arguments", {}))


def estimate_tokens(text):
    """Rough token count used for cost limits:
    number of characters / 4, rounded UP. Empty text is 0."""
    # Bug 6: // rounds down, so "abcde" (5 characters) gave 1 token instead of 2.
    # Fix: adding 3 before dividing by 4 rounds up, and empty text still gives 0.
    return (len(text) + 3) // 4


def redact_phone(text):
    """Hide 10-digit Indian mobile numbers (first digit 6-9) except the
    last 4 digits: 9876543210 -> XXXXXX3210."""
    return re.sub(r"\b[6-9]\d{9}\b", lambda m: "XXXXXX" + m.group(0)[-4:], text)
