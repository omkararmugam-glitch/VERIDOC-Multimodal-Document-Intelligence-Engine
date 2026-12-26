"""Small supervised field-label classifier with held-out confidence calibration."""
import json
import re
from pathlib import Path

import numpy as np
from scipy.special import softmax
from .security import load_json, validate_linear_artifact


def candidate(text):
    match = re.match(r"^([\w][\w /#.-]{1,50}?)\s*:\s*(\S.*?)\s*$", text)
    if not match:
        match = re.match(r"^([A-Za-z][A-Za-z /#.-]{1,50}?)\s+([$€£]?[\dA-Z][\w.,/-]*)\s*$", text)
    return match.groups() if match else None


def features(label, value):
    label = " " + label.lower().strip() + " "
    result = {"word=" + word: 1.0 for word in re.findall(r"\w+", label)}
    for size in (2, 3, 4):
        for i in range(len(label) - size + 1):
            result["char=" + label[i:i + size]] = 1.0
    result["amount"] = float(bool(re.fullmatch(r"[$€£]?[\d,]+\.\d{2}", value)))
    result["date"] = float(bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}", value)))
    result["identifier"] = float(bool(re.fullmatch(r"[A-Z]+-?\d+", value)))
    return result


class FieldModel:
    def __init__(self, artifact):
        self.classes = artifact["classes"]
        self.vocabulary = artifact["vocabulary"]
        self.weights = np.asarray(artifact["weights"])
        self.intercept = np.asarray(artifact["intercept"])
        self.temperature = artifact["temperature"]
        self.threshold = artifact["threshold"]
        self.domain_keys = artifact.get("domain_keys", {})
        self.domain_temperature = artifact.get("domain_temperature", self.temperature)
        self.domain_threshold = artifact.get("domain_threshold", self.threshold)

    @classmethod
    def load(cls, path):
        artifact=load_json(path)
        validate_linear_artifact(artifact)
        return cls(artifact)

    def logits(self, label, value, domain=None):
        logits = self.intercept.copy()
        for name, amount in features(label, value).items():
            index = self.vocabulary.get(name)
            if index is not None:
                logits += self.weights[:, index] * amount
        if domain in self.domain_keys:
            allowed = set(self.domain_keys[domain])
            logits = np.array([score if key in allowed else -1e9 for key,score in zip(self.classes,logits)])
        return logits

    def predict(self, label, value, domain=None):
        logits = self.logits(label, value, domain)
        temperature = self.domain_temperature if domain in self.domain_keys else self.temperature
        probabilities = softmax(logits / temperature)
        index = int(np.argmax(probabilities))
        return self.classes[index], float(probabilities[index])

    def extract(self, page, domain=None):
        threshold = self.domain_threshold if domain in self.domain_keys else self.threshold
        fields = []
        review = []
        for line in page["lines"]:
            parsed = candidate(line["text"])
            if parsed is None:
                continue
            label, value = parsed
            key, confidence = self.predict(label, value, domain)
            if key == "other" and confidence >= threshold:
                continue
            field = {"key": key, "value": value, "page": page["page"], "bbox": line["bbox"],
                     "evidence": line["text"], "confidence": confidence}
            if confidence < threshold or key == "other":
                review.append({**field, "reason": "uncertain_model_prediction"})
            else:
                fields.append(field)
        return fields, review
