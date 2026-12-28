"""python -m pytest tests"""
import io, sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "ml"), str(ROOT / "api")]
from app import app
from prepare import patient, split

web = app.test_client()


def send(data, name="x.jpg"):
    return web.post("/api/predict", data={"image": (io.BytesIO(data), name)})


def test_patient_numbers():
    assert patient(Path("person12_virus_3.jpeg")) == patient(Path("person12_bacteria_9.jpeg")) == "person12"
    assert patient(Path("IM-0117-0001.jpeg")) == patient(Path("NORMAL2-IM-0117-0001.jpeg")) == "normal0117"


def test_split_is_by_patient_and_repeatable():
    ids = [f"person{i}" for i in range(200)] + [f"normal{i}" for i in range(100)]
    a = split(ids + ids)
    assert a == split(ids) and len(a) == 300
    assert [list(a.values()).count(w) for w in ("train", "val", "test")] == [210, 45, 45]


def test_api_reads_the_examples():
    import json
    for x in json.loads((ROOT / "web/src/examples.json").read_text()):
        r = send((ROOT / "docs/examples" / x["file"]).read_bytes())
        assert r.status_code == 200 and abs(r.json["score"] - x["score"]) < 0.1, (x, r.json)


def test_api_refuses_bad_input():
    assert web.post("/api/predict").status_code == 400
    assert send(b"not a picture").status_code == 400
    buf = io.BytesIO(); Image.new("RGBA", (5, 900)).save(buf, "PNG")
    assert send(buf.getvalue(), "x.png").status_code == 200
