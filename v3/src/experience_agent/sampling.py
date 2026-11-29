import math
import random


def weighted_sample(items, count, score, uses, temperature, seed):
    """Sequential weighted sampling without replacement, with auditable probabilities."""
    if temperature <= 0 or count < 0:
        raise ValueError("Temperature must be positive and sample count non-negative")
    remaining, chosen, draws = list(items), [], []
    if len({x["id"] for x in remaining}) != len(remaining):
        raise ValueError("Sampling pool contains duplicate IDs")
    rng = random.Random(seed)
    while remaining and len(chosen) < count:
        logits = []
        for entry in remaining:
            value, used = float(score(entry)), uses(entry)
            if not math.isfinite(value) or used < 0:
                raise ValueError("Non-finite value or negative use count")
            logits.append(value / temperature - .5 * math.log1p(used))
        peak = max(logits)
        weights = [math.exp(x - peak) for x in logits]
        total = sum(weights)
        probabilities = [w / total for w in weights]
        draw, cumulative, index = rng.random(), 0., len(remaining) - 1
        for i, probability in enumerate(probabilities):
            cumulative += probability
            if draw < cumulative:
                index = i
                break
        entry = remaining[index]
        draws.append({"selected": entry["id"], "probabilities": {
            item["id"]: probability for item, probability in zip(remaining, probabilities)}})
        chosen.append(remaining.pop(index))
    return chosen, draws


def group_values(traces):
    """V compares complete branches from the SAME task, including continuation steps."""
    result = {}
    if len({t["id"] for t in traces}) != len(traces):
        raise ValueError("Duplicate trajectory IDs")
    for trace in traces:
        comparisons = []
        for other in traces:
            if trace["id"] == other["id"]:
                continue
            if trace["won"] and other["won"]:
                a, b = len(trace["steps"]), len(other["steps"])
                comparisons.append((b - a) / max(1, a, b))
            elif trace["won"] != other["won"]:
                comparisons.append(1. if trace["won"] else -1.)
            else:
                comparisons.append(0.)
        result[trace["id"]] = sum(comparisons) / len(comparisons) if comparisons else 0.
    return result
