"""Shared pieces: turning an action (text from a model, a dict or a list) into orders, and the text spaces."""
import json
import string

from gymnasium import spaces

# observations and actions are JSON text, so language-model agents can read and write them directly
TEXT = spaces.Text(max_length=1_000_000, charset=string.printable + "".join(chr(c) for c in range(0xA0, 0x250)))


def parse_action(action):
    """Returns (payload, error). payload = {"orders": [...], "say"?, "to"?, "thinking"?}. A model's reply with text
    around the JSON is fine: the first JSON object or list in it is used. Anything unreadable = an empty turn."""
    if action is None:
        return {"orders": []}, None
    if isinstance(action, list):
        return {"orders": action}, None
    if isinstance(action, dict):
        return (action if "orders" in action else {"orders": [action]}), None
    text = str(action)
    for a, b in (("{", "}"), ("[", "]")):
        i, j = text.find(a), text.rfind(b)
        if i >= 0 and j > i:
            try:
                return parse_action(json.loads(text[i:j + 1]))[0], None
            except ValueError:
                continue
    return {"orders": []}, "could not read any JSON orders in the action; an empty turn was sent"


def over(state):
    return bool(state.get("status") == "over" or state.get("result"))


def out_of_war(state):
    you = state.get("you") or {}
    return you.get("alive") is False
