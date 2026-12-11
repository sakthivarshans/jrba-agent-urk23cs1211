"""Task 1 (Part B) - the 6 tools the agent can call, and the checks made before any tool runs.

TOOLS    describes the tools to the model (names, arguments and types).
Toolbox  holds the data, has one method per tool, and call() - the only door to those methods.

The model is never trusted. It may send a wrong tool name, forget an argument or send "55"
instead of 55. call() answers such mistakes with {"error": "..."} so that the model can correct
itself. It never converts a value silently, because a wrong conversion could pay a wrong refund.
"""
import csv
import json
import re
from pathlib import Path

from rag import PolicySearch

# Refunds above this many rupees need a supervisor (docs/refund_policy.md).
APPROVAL_LIMIT = 300


# AI-assisted (Claude)
def _tool(name, description, properties):
    """Build one tool definition in the standard function-calling format. Every argument is required."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
            },
        },
    }


ORDER_ID = {"type": "string", "description": "Order id such as KTS1004"}

# AI-assisted (Claude)
TOOLS = [
    _tool("get_order", "Look up one order: items, amount, status and how late it was.",
          {"order_id": ORDER_ID}),
    _tool("check_pincode", "Check whether we deliver to a pincode, and the delivery fee.",
          {"pincode": {"type": "string", "description": "6-digit pincode such as 641004"}}),
    _tool("search_policy",
          "Search the policy documents: menu, prices, refunds, delivery, subscription, allergens and timings.",
          {"query": {"type": "string", "description": "The customer's question in plain words"}}),
    _tool("calculate_refund", "Work out the refund the policy allows for a delivered order. Does not pay it.",
          {"order_id": ORDER_ID,
           "reason": {"type": "string",
                      "description": "late = late delivery, quality = cold, stale or spoilt food, "
                                     "wrong_item = wrong or missing item",
                      "enum": ["late", "quality", "wrong_item"]}}),
    _tool("issue_refund", "Pay a refund. Call calculate_refund first and use exactly that amount.",
          {"order_id": ORDER_ID,
           "amount": {"type": "integer", "description": "Refund in whole rupees, from calculate_refund"}}),
    _tool("escalate_to_human", "Pass a case to a human supervisor, for example a refund that needs approval.",
          {"order_id": ORDER_ID,
           "summary": {"type": "string", "description": "One line that tells the supervisor what is needed"}}),
]


# AI-assisted (Claude) - this and the next two small helpers
def _clean_id(order_id):
    """' kts1004 ' -> 'KTS1004'"""
    return order_id.strip().upper()


def _minutes(clock):
    """'09:22' -> 562 (minutes after midnight)"""
    hours, minutes = clock.split(":")
    return int(hours) * 60 + int(minutes)


def _read_csv(path, key):
    """Read a CSV file into a dict: value of the key column -> the whole row (a dict of strings)."""
    with open(path, encoding="utf-8", newline="") as file:
        return {row[key]: row for row in csv.DictReader(file)}


# AI-assisted (Claude)
def _has_type(value, type_name):
    """True if value has the JSON type type_name ("string" or "integer")."""
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "integer":
        # In Python True and False also count as int, so bool must be ruled out separately.
        return isinstance(value, int) and not isinstance(value, bool)
    return False


# AI-assisted (Claude)
class Toolbox:
    """The data of Kurinji Tiffin Service and the 6 tools that work on it."""

    def __init__(self, data_dir="data", docs_dir="docs"):
        self.orders = _read_csv(Path(data_dir) / "orders.csv", "order_id")
        self.zones = _read_csv(Path(data_dir) / "zones.csv", "pincode")
        self.search = PolicySearch(docs_dir)
        self.refunds = []       # every refund paid in this session
        self.escalations = []   # every case passed to a supervisor in this session

    # ---------- the 6 tools ----------
    def get_order(self, order_id):
        """Return the details of one order. late_minutes is negative when the food came early."""
        order_id = _clean_id(order_id)
        row = self.orders.get(order_id)
        if row is None:
            return {"error": f"order {order_id} not found"}
        delivered = row["delivered_time"] or None  # an empty cell means not delivered
        late = _minutes(delivered) - _minutes(row["promised_time"]) if delivered else None
        return {
            "order_id": order_id,
            "customer_id": row["customer_id"],
            "items": row["items"],
            "payment": row["payment"],
            "status": row["status"],
            "promised_time": row["promised_time"],
            "amount": int(row["amount"]),
            "delivered_time": delivered,
            "late_minutes": late,
        }

    def check_pincode(self, pincode):
        """Say whether we deliver to a pincode, and for what fee."""
        if not re.fullmatch(r"[0-9]{6}", pincode):
            return {"error": "pincode must have 6 digits"}
        zone = self.zones.get(pincode)
        serviceable = zone is not None and zone["serviceable"] == "Yes"
        return {
            "pincode": pincode,
            "area": zone["area"] if zone else None,
            "serviceable": serviceable,
            "delivery_fee": int(zone["delivery_fee"]) if serviceable else None,
        }

    def search_policy(self, query):
        """Return the 3 policy paragraphs that match the question best."""
        return {"query": query, "results": self.search.search(query, k=3)}

    def calculate_refund(self, order_id, reason):
        """Apply the rules of docs/refund_policy.md. This only calculates - it pays nothing."""
        order = self.get_order(order_id)
        if "error" in order:
            return order
        if order["status"] != "Delivered":
            return {"error": f"order {order['order_id']} is {order['status']}; "
                             "only delivered orders can be refunded"}
        if reason == "wrong_item":
            percent = 100
        elif reason == "quality":
            percent = 50
        elif reason == "late":
            late = order["late_minutes"]
            percent = 50 if late >= 60 else 25 if late >= 30 else 0
        else:  # call() already rejects this; it protects anyone who calls the method directly
            raise ValueError(f"unknown reason: {reason}")
        # Whole-number arithmetic: adding 50 before // 100 rounds to the nearest rupee, halves up.
        refund = (order["amount"] * percent + 50) // 100
        return {
            "order_id": order["order_id"],
            "reason": reason,
            "percent": percent,
            "refund": refund,
            "needs_approval": refund > APPROVAL_LIMIT,
        }

    def issue_refund(self, order_id, amount):
        """Pay a refund, at most once per order.

        This tool does NOT check that the amount is fair. guardrails.check_tool_call does that
        before the agent is allowed to get here.
        """
        order_id = _clean_id(order_id)
        if order_id not in self.orders:
            return {"error": f"order {order_id} not found"}
        if any(refund["order_id"] == order_id for refund in self.refunds):
            return {"error": f"order {order_id} already refunded"}
        refund = {"order_id": order_id, "amount": amount, "refund_id": f"RF-{order_id}"}
        self.refunds.append(refund)
        return dict(refund)  # a copy, so nobody can change our record by accident

    def escalate_to_human(self, order_id, summary):
        """Open a ticket for the supervisor."""
        ticket = f"ESC-{len(self.escalations) + 1:03d}"
        self.escalations.append({"ticket": ticket, "order_id": _clean_id(order_id), "summary": summary})
        return {"ticket": ticket, "message": "A supervisor will call you within 2 hours."}

    # ---------- the dispatcher ----------
    def call(self, name, arguments):
        """Check a tool call from the model and run it. Never raises an error.

        Returns the tool's own dict, or {"error": "<what is wrong>"}.
        """
        schema = next((t["function"]["parameters"] for t in TOOLS if t["function"]["name"] == name), None)
        if schema is None:
            return {"error": f"unknown tool: {name}"}

        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (ValueError, RecursionError):
                return {"error": "arguments are not valid JSON"}
        if not isinstance(arguments, dict):  # for example a list, or a string inside a string
            return {"error": "arguments are not valid JSON"}

        for arg in schema["required"]:
            if arg not in arguments:
                return {"error": f"missing argument: {arg}"}
        for arg, value in arguments.items():
            rule = schema["properties"].get(arg)
            if rule is None:
                return {"error": f"unexpected argument: {arg}"}
            if not _has_type(value, rule["type"]):
                return {"error": f"argument {arg} must be {rule['type']}"}
            if "enum" in rule and value not in rule["enum"]:
                return {"error": f"{arg} must be one of: {', '.join(rule['enum'])}"}

        try:
            # name is safe to use here because it was found in TOOLS above.
            return getattr(self, name)(**arguments)
        except Exception as error:  # a broken tool must not crash the whole agent
            return {"error": f"tool failed: {type(error).__name__}"}
