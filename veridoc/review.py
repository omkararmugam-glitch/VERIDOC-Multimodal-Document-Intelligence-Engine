"""Evidence-preserving human review operations."""
from copy import deepcopy


def resolve(document, index, action, key=None, value=None):
    result = deepcopy(document)
    pending = [item for item in result.get("review", []) if item.get("reason") in {"uncertain_model_prediction", "recognizer_disagreement", "secondary_only_evidence"}]
    pending.sort(key=lambda item: item["confidence"])
    if index < 0 or index >= len(pending):
        raise ValueError("Review index out of range")
    item = pending[index]
    if action == "accept":
        field = {name: item[name] for name in ("key", "value", "page", "bbox", "evidence", "confidence")}
        if key:
            field["key"] = key
        if value:
            if value not in field["evidence"]:
                raise ValueError("Corrected value must be present in the evidence")
            field["value"] = value
        field["confidence"] = None
        result["fields"].append(field)
    elif action != "reject":
        raise ValueError("Unknown review action")
    result["review"].remove(item)
    result.setdefault("review_history", []).append({"action": action, "original": item, "key": key, "value": value})
    return result
