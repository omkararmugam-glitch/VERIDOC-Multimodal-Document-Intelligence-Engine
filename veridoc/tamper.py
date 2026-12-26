"""Experimental image anomaly indicators, with no authenticity verdict."""
import numpy as np
from PIL import Image


def indicators(image):
    sample = image.convert("L")
    sample.thumbnail((512, 512))
    values = np.asarray(sample, dtype=np.float32)
    blocks = []
    for y in range(0, values.shape[0]-31, 32):
        for x in range(0, values.shape[1]-31, 32):
            block = values[y:y+32, x:x+32]
            if block.std() > 8:
                blocks.append((x, y, float(np.mean(np.abs(np.diff(block, axis=1))))))
    if len(blocks) < 8:
        return []
    scores = np.array([score for _, _, score in blocks])
    median = np.median(scores)
    mad = np.median(abs(scores - median))
    if mad < 0.1:
        return []
    return [{"kind": "local_texture_outlier", "sample_bbox": [x,y,x+32,y+32],
             "sample_size": [sample.width, sample.height], "score": float((score-median)/mad),
             "interpretation": "Suspicious texture variation; possible ordinary content or scanning variation"}
            for x,y,score in blocks if abs(score-median) > 6*mad]
