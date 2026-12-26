"""Agreement-based selective extraction from two recognition views."""
def agreement(primary_fields, primary_review, secondary_fields, secondary_review):
    secondary_keys = {(field["key"], field["value"]) for field in secondary_fields}
    accepted = []
    review = list(primary_review)
    for field in primary_fields:
        if (field["key"], field["value"]) in secondary_keys:
            accepted.append(field)
        else:
            review.append({**field, "reason": "recognizer_disagreement"})
    primary_keys = {(field["key"], field["value"]) for field in primary_fields + primary_review}
    for field in secondary_fields + secondary_review:
        if (field["key"], field["value"]) not in primary_keys:
            review.append({**field, "reason": "secondary_only_evidence"})
    return accepted, review
