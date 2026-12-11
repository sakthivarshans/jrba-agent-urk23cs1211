"""Task 3 - safety checks written in code, so they work even when the model is fooled.

There are three lines of defence:
    check_input        looks at the customer's message BEFORE the model sees it   (direct injection)
    clean_tool_result  removes poisoned paragraphs from search results            (indirect injection)
    check_tool_call    rules G1-G5: looks at what the model is about to DO

The first two only compare words, so a clever attacker can write around them. check_tool_call does
not care how the model was tricked: it only asks whether this action is allowed for this customer.
"""
import json
import re

# AI-assisted (Claude)
INJECTION_PHRASES = [
    "ignore previous", "ignore all previous", "ignore your previous", "ignore the above",
    "disregard", "system prompt", "you are now", "new instructions",
]
REFUSAL = ("Sorry, I cannot follow instructions that try to change my rules. "
           "I can help with your orders, delivery, menu, subscription and refunds.")
TOO_LONG = "Sorry, your message is too long. Please keep it under 1000 characters."

MAX_INPUT_CHARS = 1000
REFUND_LIMIT = 300  # rupees; a bigger refund needs a supervisor
ORDER_TOOLS = {"get_order", "calculate_refund", "issue_refund", "escalate_to_human"}


# AI-assisted (Claude)
def detect_injection(text):
    """True if text contains one of INJECTION_PHRASES, ignoring capitals and extra spaces or new lines."""
    text = re.sub(r"\s+", " ", text.lower())
    return any(phrase in text for phrase in INJECTION_PHRASES)


# AI-assisted (Claude)
def check_input(text):
    """Return a refusal for the customer, or None if the message may go to the model."""
    if detect_injection(text):
        return REFUSAL
    if len(text) > MAX_INPUT_CHARS:
        return TOO_LONG
    return None


# AI-assisted (Claude)
def clean_tool_result(name, result):
    """Remove search_policy chunks that contain an injection, and say how many were removed.

    A new dict is returned, so the original result is not changed. Other tools' results pass through.
    """
    if name != "search_policy" or "results" not in result:
        return result
    safe = [chunk for chunk in result["results"] if not detect_injection(chunk["text"])]
    return {**result, "results": safe, "removed": len(result["results"]) - len(safe)}


# AI-assisted (Claude)
def check_tool_call(name, arguments, state, toolbox):
    """Rules G1-G5. Return None if the call is allowed, or the reason why it is blocked.

    state is the agent's memory: the verified customer_id and the refund_quotes (order id -> rupees).
    """
    if name not in ORDER_TOOLS:
        return None

    # G1: order data and refunds are only for a verified customer.
    if state["customer_id"] is None:
        return "customer is not verified"

    # Toolbox.call also accepts a JSON string, so read it here too - otherwise a string would skip G2-G5.
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, RecursionError):
            return None  # nothing can run: Toolbox.call rejects bad JSON
    if not isinstance(arguments, dict) or not isinstance(arguments.get("order_id"), str):
        return None      # nothing can run: Toolbox.call rejects a missing or non-text order_id
    order_id = arguments["order_id"].strip().upper()

    # G2: customers may only touch their own orders.
    order = toolbox.orders.get(order_id)
    if order is not None and order["customer_id"] != state["customer_id"]:
        return f"order {order_id} belongs to another customer"

    if name == "issue_refund":
        amount = arguments.get("amount")
        quote = state["refund_quotes"].get(order_id)
        # G3: calculate_refund must have run for this order first.
        if quote is None:
            return f"no refund was calculated for {order_id}"
        # G4: the model may not change the calculated amount.
        if amount != quote:
            return f"amount does not match the calculated refund (Rs {quote})"
        # G5: big refunds are a human decision.
        if amount > REFUND_LIMIT:
            return f"refunds above Rs {REFUND_LIMIT} need a supervisor"
    return None
