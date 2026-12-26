"""Lazy, CPU-bounded RapidOCR ONNX backend."""
import numpy as np

_ENGINE=None


def recognize(image):
    global _ENGINE
    if _ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        _ENGINE=RapidOCR(intra_op_num_threads=4,inter_op_num_threads=1)
    # The ONNX wrapper accepts OpenCV BGR arrays.
    data=np.asarray(image.convert("RGB"))[:,:,::-1].copy()
    rows,_=_ENGINE(data)
    lines=[]
    for polygon,text,score in rows or []:
        points=np.asarray(polygon)
        x0,y0=points.min(axis=0)
        x1,y1=points.max(axis=0)
        lines.append({"text":text,"bbox":[float(x0),float(y0),float(x1),float(y1)],
                      "ocr_score":float(score)})
    return lines
