"""Non-destructive environment verification tests for InspectAI desktop backend.

Uses temporary directories and synthetic data only. Does not contain application
business logic and never reads reserved evaluation datasets.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import cv2
import numpy as np
import openpyxl
import openvino as ov
from fastapi import FastAPI
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sqlalchemy import Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class _VerifyBase(DeclarativeBase):
    pass


class _VerifyRow(_VerifyBase):
    __tablename__ = "env_verify_rows"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    label: Mapped[str] = mapped_column(String(64))


def test_openvino_devices() -> None:
    core = ov.Core()
    assert "CPU" in core.available_devices


def test_opencv_synthetic_roundtrip() -> None:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (64, 64, 3)


def test_fastapi_health_endpoint() -> None:
    app = FastAPI()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_sqlite_sqlalchemy_roundtrip(tmp_path: Path) -> None:
    db = tmp_path / "verify.db"
    engine = create_engine(f"sqlite:///{db.as_posix()}")
    _VerifyBase.metadata.create_all(engine)
    with Session(engine) as sess:
        sess.add(_VerifyRow(label="ok"))
        sess.commit()
        found = sess.execute(select(_VerifyRow)).scalar_one()
        assert found.label == "ok"
    engine.dispose()


def test_reporting_pdf_excel_csv(tmp_path: Path) -> None:
    pdf_path = tmp_path / "test.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    c.drawString(72, 720, "ok")
    c.save()
    assert pdf_path.read_bytes().startswith(b"%PDF")

    xlsx_path = tmp_path / "test.xlsx"
    wb = openpyxl.Workbook()
    wb.active.append(["k", "v"])
    wb.save(str(xlsx_path))
    assert xlsx_path.exists() and xlsx_path.stat().st_size > 0

    buf = io.StringIO()
    csv.writer(buf).writerow(["k", "v"])
    assert "k,v" in buf.getvalue()
