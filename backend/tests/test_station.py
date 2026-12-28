import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import station


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(station, "HOME", tmp_path)
    with TestClient(station.app) as c:
        assert c.get("/inspections").status_code == 401
        c.headers["Authorization"] = "Bearer " + station.TOKEN
        yield c


def test_sample_is_ephemeral(client):
    s = client.get("/samples/metal_nut").json()
    assert s["raw"] == pytest.approx(0.18038714, abs=0.0001)
    assert s["z"] == pytest.approx(-1.15417, abs=0.01)
    assert client.get("/inspections").json() == []


def test_invalid_upload(client):
    item = {"batch": "test", "name": "bad.jpg", "product": "screw", "data": "abcd"}
    assert client.post("/inspect", json=item).status_code == 422
    assert client.get("/inspections").json() == []


def test_manual_review_and_padding(client):
    im = np.full((100, 400, 3), 120, np.uint8)
    item = {
        "batch": "test",
        "name": "test.png",
        "product": "pcb1",
        "data": base64.b64encode(station.encode(im)).decode(),
    }
    key = client.post("/inspect", json=item).json()
    result = client.get("/inspections/" + key).json()
    assert result["events"] == []
    assert result["box"] == [0, 147, 392, 98]
    assert np.max(result["grid"][:6]) == 0
    heat = cv2.imdecode(
        np.frombuffer(base64.b64decode(result["heat"].split(",")[1]), np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    assert heat.shape == (98, 392, 4)
    event = {
        "version": 0,
        "operator": "tester",
        "verdict": "Reject",
        "id": key,
        "reason": "Manual",
    }
    assert client.post("/feedback", json=event).status_code == 200
    assert client.post("/feedback", json=event).status_code == 409
    event.update(version=1, verdict="Accept")
    assert client.post("/feedback", json=event).status_code == 200
    assert [e["verdict"] for e in client.get("/inspections").json()[0]["events"]] == [
        "Reject",
        "Accept",
    ]
