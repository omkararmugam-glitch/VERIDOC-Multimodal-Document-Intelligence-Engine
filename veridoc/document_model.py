"""Portable document-type classifier combining text and coarse page geometry."""
import json
import re
from pathlib import Path

import numpy as np
from scipy.special import softmax
from .security import load_json, validate_linear_artifact


def document_features(document, layout=True):
    words = re.findall(r"[a-z]+", " ".join(
        line["text"].lower() for page in document["pages"] for line in page["lines"]))
    features = {"word="+word: 1.0 for word in words}
    for first,second in zip(words, words[1:]):
        features["pair="+first+" "+second] = 1.0
    if layout:
        pages = document["pages"]
        features["page_count"] = min(len(pages),5)/5
        lines = [line for page in pages for line in page["lines"]]
        features["line_count"] = min(len(lines),40)/40
        if lines:
            widths = [(line["bbox"][2]-line["bbox"][0])/page["width"]
                      for page in pages for line in page["lines"]]
            features["mean_width"] = float(np.mean(widths))
            features["colon_fraction"] = sum(":" in line["text"] for line in lines)/len(lines)
            features["columns"] = max(page.get("columns",1) for page in pages)/2
    return features


class DocumentModel:
    def __init__(self, artifact):
        self.classes = artifact["classes"]
        self.vocabulary = artifact["vocabulary"]
        self.weights = np.asarray(artifact["weights"])
        self.intercept = np.asarray(artifact["intercept"])
        self.temperature = artifact["temperature"]
        self.threshold = artifact["threshold"]
        self.layout = artifact["layout"]

    @classmethod
    def load(cls,path):
        artifact=load_json(path)
        validate_linear_artifact(artifact)
        return cls(artifact)

    def predict(self,document):
        logits = self.intercept.copy()
        for name,value in document_features(document,self.layout).items():
            index = self.vocabulary.get(name)
            if index is not None:
                logits += self.weights[:,index]*value
        probabilities = softmax(logits/self.temperature)
        index = int(probabilities.argmax())
        return {"label":self.classes[index] if probabilities[index]>=self.threshold else "unknown",
                "candidate":self.classes[index],"confidence":float(probabilities[index]),
                "abstained":bool(probabilities[index]<self.threshold)}
