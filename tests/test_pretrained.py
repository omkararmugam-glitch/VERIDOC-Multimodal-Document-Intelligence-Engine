"""Integration checks for authorized local pretrained resources."""
from pathlib import Path

import pytest


@pytest.mark.skipif(not Path("models/receipt-total-rapid-v1.json").exists() or not Path("datasets/cord-v2-external/data").exists(),reason="External model not provisioned")
def test_rapid_receipt_evidence(tmp_path):
    pytest.importorskip("rapidocr_onnxruntime")
    from veridoc.external_experiment import receipt_rows,extract_receipt
    _,image,_,_=next(receipt_rows("test",1))
    path=tmp_path/"receipt.png"
    image.save(path)
    result=extract_receipt(path,"models/receipt-total-rapid-v1.json")
    assert result[0]["normalized"]=="60000"
    assert result[0]["evidence"]["bbox"]
    assert not result[0]["review"]


@pytest.mark.skipif(not Path("models/pretrained/smolvlm-256m/model.safetensors").exists(),reason="Checkpoint not provisioned")
def test_local_vision_checkpoint():
    pytest.importorskip("torchvision")
    from veridoc.vision import understand
    result=understand("results/ocr_probe.png","models/pretrained/smolvlm-256m","Read the invoice total. Answer only the number.")
    assert result[0]["proposal"]=="123.45"
    assert result[0]["status"]=="unverified_visual_proposal"


@pytest.mark.skipif(not Path("models/pretrained/table-transformer/model.safetensors").exists(),reason="Checkpoint not provisioned")
def test_pretrained_table_structure():
    pytest.importorskip("torchvision")
    pytest.importorskip("rapidocr_onnxruntime")
    from PIL import Image
    from veridoc.table_model import TableModel
    model=TableModel("models/pretrained/table-transformer")
    with Image.open("datasets/table-transformer-v1/ruled-2.png") as image:
        result=model.extract(image)
    assert result["cells"]==[["11","12"],["21","22"]]
    assert len(result["evidence"])==4


@pytest.mark.skipif(not Path("models/pretrained/trocr-small-handwritten/pytorch_model.bin").exists(),reason="Checkpoint not provisioned")
def test_handwriting_checkpoint():
    pytest.importorskip("torchvision")
    pytest.importorskip("sentencepiece")
    from PIL import Image
    from veridoc.handwriting import HandwritingModel
    model=HandwritingModel("models/pretrained/trocr-small-handwritten")
    with Image.open("datasets/handwritten-lines-v1/line-0.png") as image:
        result=model.read(image)
    assert isinstance(result["text"],str)
    assert result["seconds"]>0
