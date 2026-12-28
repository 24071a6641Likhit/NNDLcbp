"""Local inspection service. The desktop shell owns the server lifetime."""

import base64
import json
import os
import secrets
import socket
import sqlite3
import sys
import threading
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = "20000000"
from typing import Literal

import cv2
import numpy as np
import openvino as ov
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "work/v1_exp/results"
MODEL = "full_E_2x128_s43"
STATS = json.loads((RESULTS / "FINAL_TEST_RESULTS.json").read_bytes())[
    "norm_stats_fit_only"
][MODEL]
HOME = Path(
    os.environ.get("INSPECTAI_HOME", Path(os.environ["LOCALAPPDATA"]) / "InspectAI/v1")
)
TOKEN = secrets.token_hex(32)
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://tauri.localhost",
        "https://tauri.localhost",
        "http://localhost:1420",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)
lock = threading.Lock()
engine = None


@app.middleware("http")
async def authenticate(request: Request, call_next):
    from fastapi.responses import JSONResponse

    if request.method != "OPTIONS" and not secrets.compare_digest(
        request.headers.get("authorization", ""), "Bearer " + TOKEN
    ):
        return JSONResponse({"detail": "Invalid session"}, 401)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


def database():
    HOME.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(HOME / "station.sqlite3")
    db.execute(
        "CREATE TABLE IF NOT EXISTS items(id TEXT PRIMARY KEY, info TEXT, original BLOB, heat BLOB)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS decisions(item TEXT, version INTEGER, event TEXT, PRIMARY KEY(item,version))"
    )
    return db


def encode(im, ext=".png"):
    ok, data = cv2.imencode(ext, im)
    if not ok:
        raise ValueError("Image encoding failed")
    return data.tobytes()


def uri(data):
    return "data:image/png;base64," + base64.b64encode(data).decode()


def thumbnail(im):
    return uri(encode(cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA)))


def models():
    global engine
    with lock:
        if engine is None:
            core = ov.Core()
            for device in ["GPU", "CPU"]:
                try:
                    enc, dec = [
                        core.compile_model(
                            str(RESULTS / "exports" / MODEL / (name + "_ov.xml")),
                            device,
                            {"INFERENCE_PRECISION_HINT": "f32"},
                        )
                        for name in ("encoder", "decoder")
                    ]
                    engine = enc, dec, device
                    break
                except RuntimeError:
                    if device == "CPU":
                        raise
    return engine


def analyze(im, product):
    enc, dec, device = models()
    h, w = im.shape[:2]
    s = 392 if product.startswith("pcb") else 256
    scale = min(s / w, s / h)
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (s - a) // 2, (s - b) // 2
    small = cv2.resize(
        im, (a, b), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    canvas = cv2.copyMakeBorder(small, y, s - b - y, x, s - a - x, cv2.BORDER_REPLICATE)
    rgb = (
        cv2.resize(canvas, (252, 252), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(
            np.float32
        )
        / 255
    )
    rgb -= [0.485, 0.456, 0.406]
    rgb /= [0.229, 0.224, 0.225]
    mask = np.zeros((s, s), np.float32)
    mask[y : y + b, x : x + a] = 1
    valid = (
        cv2.resize(mask, (252, 252), interpolation=cv2.INTER_AREA)
        .reshape(18, 14, 18, 14)
        .mean((1, 3))
        > 0
    )
    with lock:
        t = time.perf_counter()
        features = enc([np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])])[0]
        outputs = dec([features])
        ms = (time.perf_counter() - t) * 1000

    def unit(z):
        return z / np.maximum(np.linalg.norm(z, axis=0), 1e-8)

    grid = np.zeros((18, 18), np.float32)
    for i in range(2):
        target = features[i + 1, 0, 5:].T.reshape(384, 18, 18)
        grid += 0.5 * np.clip(1 - (unit(target) * unit(outputs[i][0])).sum(0), 0, 2)
    grid[~valid] = 0
    if not np.isfinite(grid).all():
        raise HTTPException(500, "Invalid model output")
    raw = float(grid.max())
    stats = STATS[product]
    cropped = cv2.resize(grid, (s, s))[y : y + b, x : x + a]
    intensity = np.clip(
        (cropped - grid[valid].min()) / max(float(np.ptp(grid[valid])), 1e-7), 0, 1
    )
    color = cv2.applyColorMap((intensity * 255).astype("uint8"), cv2.COLORMAP_HOT)
    heat = np.dstack((color, (intensity**2 * 255).astype("uint8")))
    return {
        "model": MODEL,
        "device": device,
        "ms": round(ms, 1),
        "width": w,
        "height": h,
        "product": product,
        "raw": raw,
        "z": (raw - stats["loc"]) / stats["scale"],
        "grid": grid.tolist(),
        "box": [x, y, a, b],
    }, encode(heat)


def now():
    return datetime.now(UTC).isoformat()


def samples():
    for product in (
        "metal_nut",
        "screw",
        "cable",
        "transistor",
        "bottle",
        "zipper",
        "capsule",
        "pill",
    ):
        path = ROOT / "work/v1/manifests" / f"mvtec_ad-{product}.jsonl"
        with path.open() as f:
            row = next(
                r
                for r in map(json.loads, f)
                if r["role"] == "validation" and r["label"] == 0
            )
        yield product, ROOT / "datasets_raw" / row["raw"]


@app.get("/station")
def station():
    demo = []
    for product, path in samples():
        if path.is_file():
            demo.append(
                {
                    "product": product,
                    "name": path.name,
                    "thumb": thumbnail(cv2.imread(str(path))),
                }
            )
    return {"products": list(STATS), "samples": demo, "model": MODEL}


@app.get("/samples/{product}")
def sample(product: str):
    path = dict(samples()).get(product)
    if not path or not path.exists():
        raise HTTPException(404, "Sample unavailable")
    im = cv2.imread(str(path))
    info, heat = analyze(im, product)
    return dict(
        **info,
        name=path.name,
        image=uri(encode(im)),
        heat=uri(heat),
        events=[],
        id="",
        created=now(),
    )


class Upload(BaseModel):
    product: str
    name: str = Field(min_length=1, max_length=240)
    data: str = Field(max_length=28000000)
    batch: str = Field(max_length=64)


@app.post("/inspect")
def inspect(item: Upload):
    if item.product not in STATS:
        raise HTTPException(422, "Select a supported product")
    try:
        im = cv2.imdecode(
            np.frombuffer(base64.b64decode(item.data, validate=True), np.uint8),
            cv2.IMREAD_COLOR,
        )
        if im is None or min(im.shape[:2]) < 16:
            raise ValueError()
    except (ValueError, cv2.error):
        raise HTTPException(
            422, "Unsupported image. Use 16 px or larger and up to 20 megapixels."
        )
    info, heat = analyze(im, item.product)
    info.update(
        id=uuid4().hex,
        created=now(),
        name=item.name,
        batch=item.batch,
        thumb=thumbnail(im),
    )
    original = encode(im)
    with closing(database()) as db, db:
        db.execute(
            "INSERT INTO items VALUES(?,?,?,?)",
            (info["id"], json.dumps(info), original, heat),
        )
    return info["id"]


def records(key=None):
    with closing(database()) as db:
        sql = (
            "SELECT info,original,heat FROM items WHERE id=?"
            if key
            else "SELECT info FROM items ORDER BY rowid DESC"
        )
        rows = []
        for rec in db.execute(sql, (key,) if key else ()):
            info = json.loads(rec[0])
            info["events"] = [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT event FROM decisions WHERE item=? ORDER BY version",
                    (info["id"],),
                )
            ]
            if key:
                info.update(image=uri(rec[1]), heat=uri(rec[2]))
            else:
                info.pop("grid")
            rows.append(info)
        return rows


@app.get("/inspections")
def history():
    return records()


@app.get("/inspections/{key}")
def detail(key: str):
    rows = records(key)
    if not rows:
        raise HTTPException(404, "Inspection unavailable")
    return rows[0]


class Review(BaseModel):
    id: str
    version: int = Field(ge=0)
    operator: str = Field(max_length=60)
    reason: str = Field(max_length=500)
    verdict: Literal["Accept", "Reject"]


@app.post("/feedback")
def feedback(review: Review):
    if not review.operator.strip() or not review.reason.strip():
        raise HTTPException(422, "Operator and reason required")
    with closing(database()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM items WHERE id=?", (review.id,)).fetchone():
            raise HTTPException(404, "Missing inspection")
        if (
            db.execute(
                "SELECT count(*) FROM decisions WHERE item=?", (review.id,)
            ).fetchone()[0]
            != review.version
        ):
            raise HTTPException(409, "Review changed. Reopen the inspection.")
        event = dict(**review.model_dump(), created=now())
        db.execute(
            "INSERT INTO decisions VALUES(?,?,?)",
            (review.id, review.version + 1, json.dumps(event)),
        )
    return event


if __name__ == "__main__":
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))

    def monitor():
        sys.stdin.buffer.read()
        server.should_exit = True

    threading.Thread(target=monitor, daemon=True).start()

    def ready():
        while not server.started:
            time.sleep(0.02)
        print(
            json.dumps(
                {"url": f"http://127.0.0.1:{sock.getsockname()[1]}", "token": TOKEN}
            ),
            flush=True,
        )

    threading.Thread(target=ready, daemon=True).start()
    server.run(sockets=[sock])
