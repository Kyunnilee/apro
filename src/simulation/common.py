"""Reads the model's JSON action out of its reply.
"""
import json
import re


def parse_action(reply, key):
    """the last JSON object in the reply that contains `key` (flat objects only), or None"""
    for m in reversed(list(re.finditer(r'\{[^{}]*\}', reply or '', re.S))):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and key in obj:
            return obj
    return None
