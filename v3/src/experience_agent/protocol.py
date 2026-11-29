"""Wire schemas and fail-closed validation; no silent rewriting of model output."""
import math


def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def array(items, maximum=None):
    result = {"type": "array", "items": items}
    if maximum is not None:
        result["maxItems"] = maximum
    return result


TEXT = {"type": "string"}
TEXTS = array(TEXT)
EXCEPTIONS = array(TEXT, 3)
KINDS = ("error", "environment", "planner")
TOOLS = ("look", "inventory", "go", "open", "close", "take", "move", "clean", "heat", "cool", "use", "examine", "environment")
CONTENTS = {
    "error": obj({"state": TEXT, "error": TEXT, "correction": TEXT,
                  "observed_effect": TEXT, "exceptions": EXCEPTIONS}),
    "environment": obj({"state": TEXT, "rule": TEXT, "usage_advice": TEXT,
                        "exceptions": EXCEPTIONS}),
    "planner": obj({"goal_pattern": TEXT, "conditions": TEXTS, "strategy": TEXT,
                    "workflow": array(TEXT, 12), "exceptions": EXCEPTIONS}),
    "selection": obj({"state": TEXT, "possible_problem": TEXT,
                      "selection_advice": TEXTS, "avoid": TEXTS}),
}
PLAN = obj({"name": TEXT, "strategy": TEXT, "steps": array(TEXT, 12)})
EVIDENCE = obj({"branch_id": TEXT, "steps": array({"type": "integer", "minimum": 1})})
FACT = obj({"text": TEXT, "steps": array({"type": "integer", "minimum": 0})})
SUMMARY = obj({"confirmed_progress": array(FACT, 8), "current_state": array(FACT, 10),
               "failed_attempts": array(FACT, 6), "remaining_goals": array(TEXT, 6),
               "uncertain": array(TEXT, 6)})
REFLECTION = obj({"diagnosis": TEXT, "guidance": array(TEXT, 6), "evidence_steps": array({"type": "integer", "minimum": 1}),
                  "revised_plan": PLAN})


def validate(value, schema, path="$"):
    expected = schema.get("type")
    if isinstance(expected, list):
        for kind in expected:
            try:
                validate(value, {**schema, "type": kind}, path)
                break
            except ValueError:
                pass
        else:
            raise ValueError(f"{path}: expected {expected}")
        return
    valid = {"object": isinstance(value, dict), "array": isinstance(value, list),
             "string": isinstance(value, str), "boolean": isinstance(value, bool),
             "integer": isinstance(value, int) and not isinstance(value, bool),
             "number": isinstance(value, (int, float)) and not isinstance(value, bool)
                       and math.isfinite(value), "null": value is None}
    if expected and not valid.get(expected, False):
        raise ValueError(f"{path}: expected {expected}, got {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: value outside allowed choices")
    if expected == "object":
        properties = schema.get("properties", {})
        missing = set(schema.get("required", [])) - set(value)
        if missing or (schema.get("additionalProperties") is False and set(value) - set(properties)):
            raise ValueError(f"{path}: missing or unexpected object fields")
        for key, item in value.items():
            if key in properties:
                validate(item, properties[key], f"{path}.{key}")
    elif expected == "array":
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", math.inf):
            raise ValueError(f"{path}: array length outside bounds")
        if schema.get("uniqueItems") and len({repr(v) for v in value}) != len(value):
            raise ValueError(f"{path}: duplicate array items")
        for index, item in enumerate(value):
            validate(item, schema["items"], f"{path}[{index}]")
    elif expected in {"integer", "number"}:
        if value < schema.get("minimum", -math.inf) or value > schema.get("maximum", math.inf):
            raise ValueError(f"{path}: number outside bounds")


def validate_evidence(evidence, traces):
    lookup = {t["id"]: t for t in traces}
    for ref in evidence:
        if ref["branch_id"] not in lookup or not ref["steps"]:
            raise ValueError("Evidence must reference an observed branch and at least one step")
        length = len(lookup[ref["branch_id"]]["steps"])
        if any(isinstance(i, bool) or not isinstance(i, int) or not 1 <= i <= length for i in ref["steps"]):
            raise ValueError("Evidence step does not exist in the saved trajectory")
