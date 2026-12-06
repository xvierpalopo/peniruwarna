"""Tiny JSON-Schema subset validator for contracts/*.schema.json (no third-party deps).

Supports: type, enum, const, required, properties, additionalProperties(false),
items, minItems, maxItems, minimum, maximum, minLength, pattern, oneOf, $ref (#/$defs/..).
"""
from __future__ import annotations

import json
import os
import re

CONTRACTS_DIR = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", "..", "contracts"))
_cache: dict[str, dict] = {}

_TYPES = {
    "object": dict, "array": list, "string": str, "boolean": bool, "null": type(None),
}


def load(name: str) -> dict:
    if name not in _cache:
        with open(os.path.join(CONTRACTS_DIR, name + ".schema.json"), encoding="utf-8") as f:
            _cache[name] = json.load(f)
    return _cache[name]


def _is_type(v, t):
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    return isinstance(v, _TYPES[t])


def _errors(v, s, root, path):
    if "$ref" in s:
        s = root["$defs"][s["$ref"].split("/")[-1]]
    errs = []
    if "oneOf" in s:
        if sum(1 for sub in s["oneOf"] if not _errors(v, sub, root, path)) != 1:
            errs.append("%s: must match exactly one schema" % path)
        return errs
    if "const" in s and v != s["const"]:
        return ["%s: must be %r" % (path, s["const"])]
    if "enum" in s and v not in s["enum"]:
        return ["%s: %r not in %s" % (path, v, s["enum"])]
    if "type" in s:
        types = s["type"] if isinstance(s["type"], list) else [s["type"]]
        if not any(_is_type(v, t) for t in types):
            return ["%s: expected %s" % (path, "|".join(types))]
    if isinstance(v, dict):
        for k in s.get("required", []):
            if k not in v:
                errs.append("%s.%s: required" % (path, k))
        props = s.get("properties", {})
        for k, sub in props.items():
            if k in v:
                errs += _errors(v[k], sub, root, path + "." + k)
        if s.get("additionalProperties") is False:
            errs += ["%s.%s: unknown field" % (path, k) for k in v if k not in props]
    if isinstance(v, list):
        if len(v) < s.get("minItems", 0) or len(v) > s.get("maxItems", 1 << 30):
            errs.append("%s: bad length %d" % (path, len(v)))
        if "items" in s:
            for i, item in enumerate(v):
                errs += _errors(item, s["items"], root, "%s[%d]" % (path, i))
    if _is_type(v, "number"):
        if "minimum" in s and v < s["minimum"]:
            errs.append("%s: < %s" % (path, s["minimum"]))
        if "maximum" in s and v > s["maximum"]:
            errs.append("%s: > %s" % (path, s["maximum"]))
    if isinstance(v, str):
        if len(v) < s.get("minLength", 0):
            errs.append("%s: too short" % path)
        if "pattern" in s and not re.search(s["pattern"], v):
            errs.append("%s: must match %s" % (path, s["pattern"]))
    return errs


def validate(value, schema_name: str, def_name: str) -> list[str]:
    root = load(schema_name)
    return _errors(value, {"$ref": "#/$defs/" + def_name}, root, def_name)
