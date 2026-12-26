"""Follow-up model and evaluation regression tests."""
from pathlib import Path

from PIL import Image
import pytest

from veridoc.digits import recognize_digit_line


def test_separated_digit_evidence():
    with Image.open("datasets/handwritten-lines-v1/line-0.png") as image:
        result=recognize_digit_line(image,Path("models/handwritten-digit-v1.json"))
        assert len(result["candidate"])==4
        assert len(result["digits"])==4
        for digit in result["digits"]:
            x0,y0,x1,y1=digit["bbox"]
            assert 0<=x0<x1<=image.width and 0<=y0<y1<=image.height
            assert 0<=digit["score"]<=1


def test_chart_answer_normalization():
    pytest.importorskip("pyarrow")
    from veridoc.followup_evaluation import chart_correct
    assert chart_correct("The answer is 10.",["10"])==(True,True)
    assert chart_correct("10.3",["10"])==(False,True)
    assert chart_correct("12",["10"])==(False,False)


def test_cropped_handwriting_stays_bounded():
    from PIL import ImageDraw
    from veridoc.handwriting import prepare
    image=Image.new("RGB",(200,60),"white")
    ImageDraw.Draw(image).rectangle((50,20,140,40),fill="black")
    cropped=prepare(image)
    assert cropped.width<image.width and cropped.height<image.height
    assert cropped.mode=="RGB"
