import os
import uuid
import json
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO

try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError
except Exception:
    boto3 = None

app = FastAPI(title="Pothik Waterlogging Backend API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.getenv("MODEL_PATH", "/app/best.pt")
DATA_DIR = os.getenv("DATA_DIR", "/app/storage_local")
REPORTS_FILE = os.path.join(DATA_DIR, "reports.json")
CCTV_FILE = os.path.join(DATA_DIR, "cctv_sources.json")

S3_ENDPOINT = os.getenv("S3_ENDPOINT", "")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY", "")
S3_SECRET_KEY = os.getenv("S3_SECRET_KEY", "")
S3_BUCKET = os.getenv("S3_BUCKET", "pothik-bucket")
S3_REGION = os.getenv("S3_REGION", "us-east-1")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(os.path.join(DATA_DIR, "uploads"), exist_ok=True)

model = None
if os.path.exists(MODEL_PATH):
    model = YOLO(MODEL_PATH)


BLUE_STYLE_MAP: Dict[str, Dict[str, Any]] = {
    "level_0_dry": {
        "label": "Dry (Level 0)",
        "severity": 0,
        "blue_color": "#bfdbfe",
        "fill_opacity": 0.15,
        "road_width": 4,
    },
    "level_1_wet": {
        "label": "Wet Road (Level 1)",
        "severity": 1,
        "blue_color": "#60a5fa",
        "fill_opacity": 0.40,
        "road_width": 6,
    },
    "level_2_ankel_water": {
        "label": "Ankle Water (Level 2)",
        "severity": 2,
        "blue_color": "#2563eb",
        "fill_opacity": 0.65,
        "road_width": 8,
    },
    "level_3_wheel_high_water": {
        "label": "Wheel / High Water (Level 3)",
        "severity": 3,
        "blue_color": "#1e3a8a",
        "fill_opacity": 0.85,
        "road_width": 10,
    },
}


class CCTVRegisterRequest(BaseModel):
    name: str
    stream_url: str
    lat: float
    lng: float
    road_name: Optional[str] = "Unnamed Road"


def _load_json(path: str, default: Any) -> Any:
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _save_json(path: str, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _get_s3_client():
    if not boto3 or not S3_ENDPOINT or not S3_ACCESS_KEY or not S3_SECRET_KEY:
        return None
    try:
        client = boto3.client(
            "s3",
            endpoint_url=S3_ENDPOINT,
            aws_access_key_id=S3_ACCESS_KEY,
            aws_secret_access_key=S3_SECRET_KEY,
            region_name=S3_REGION,
        )
        existing = [b["Name"] for b in client.list_buckets().get("Buckets", [])]
        if S3_BUCKET not in existing:
            client.create_bucket(Bucket=S3_BUCKET)
        return client
    except Exception:
        return None


def _store_image_bytes(image_bytes: bytes, filename: str) -> str:
    local_path = os.path.join(DATA_DIR, "uploads", filename)
    with open(local_path, "wb") as f:
        f.write(image_bytes)

    s3_client = _get_s3_client()
    if s3_client is not None:
        try:
            s3_client.put_object(
                Bucket=S3_BUCKET,
                Key=f"uploads/{filename}",
                Body=image_bytes,
                ContentType="image/jpeg",
            )
            return f"s3://{S3_BUCKET}/uploads/{filename}"
        except (BotoCoreError, ClientError, Exception):
            pass

    return f"local://{local_path}"


def _classify_image_bytes(image_bytes: bytes) -> Dict[str, Any]:
    if model is None:
        raise HTTPException(
            status_code=500,
            detail=f"Model not loaded. Expected weights at {MODEL_PATH}",
        )

    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    results = model.predict(img, verbose=False)
    res = results[0]

    probs = res.probs
    top1_idx = int(probs.top1)
    confidence = float(probs.top1conf)
    names = res.names or {}
    raw_class = str(names.get(top1_idx, f"class_{top1_idx}"))

    normalized_key = raw_class.lower().replace(" ", "_")
    style = BLUE_STYLE_MAP.get(
        normalized_key,
        {
            "label": raw_class,
            "severity": 1,
            "blue_color": "#3b82f6",
            "fill_opacity": 0.5,
            "road_width": 6,
        },
    )

    all_probs = {}
    if probs.data is not None:
        prob_list = probs.data.cpu().numpy().tolist()
        for idx, p_val in enumerate(prob_list):
            cname = str(names.get(idx, f"class_{idx}"))
            all_probs[cname] = round(float(p_val), 4)

    return {
        "class_name": raw_class,
        "confidence": round(confidence, 4),
        "severity": style["severity"],
        "label": style["label"],
        "blue_color": style["blue_color"],
        "fill_opacity": style["fill_opacity"],
        "road_width": style["road_width"],
        "probabilities": all_probs,
    }


def _record_report(
    image_bytes: bytes,
    lat: float,
    lng: float,
    source: str,
    road_name: str,
    camera_name: Optional[str] = None,
) -> Dict[str, Any]:
    prediction = _classify_image_bytes(image_bytes)
    report_id = str(uuid.uuid4())[:8]
    timestamp = datetime.now(timezone.utc).isoformat()
    filename = f"{report_id}_{source}.jpg"
    storage_uri = _store_image_bytes(image_bytes, filename)

    report = {
        "id": report_id,
        "timestamp": timestamp,
        "source": source,
        "camera_name": camera_name,
        "road_name": road_name or "Unnamed Road",
        "lat": float(lat),
        "lng": float(lng),
        "storage_uri": storage_uri,
        **prediction,
    }

    reports = _load_json(REPORTS_FILE, [])
    reports.append(report)
    _save_json(REPORTS_FILE, reports)
    return report


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": MODEL_PATH,
    }


@app.post("/api/predict")
async def predict_from_upload(
    file: UploadFile = File(...),
    lat: float = Form(...),
    lng: float = Form(...),
    source: str = Form("phone"),
    road_name: str = Form("Unnamed Road"),
):
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    report = _record_report(
        image_bytes=image_bytes,
        lat=lat,
        lng=lng,
        source=source,
        road_name=road_name,
    )
    return {"status": "success", "report": report}


@app.post("/api/cctv/register")
def register_cctv(payload: CCTVRegisterRequest):
    sources = _load_json(CCTV_FILE, [])
    entry = {
        "id": str(uuid.uuid4())[:8],
        "name": payload.name,
        "stream_url": payload.stream_url,
        "lat": payload.lat,
        "lng": payload.lng,
        "road_name": payload.road_name or "Unnamed Road",
        "registered_at": datetime.now(timezone.utc).isoformat(),
    }
    sources.append(entry)
    _save_json(CCTV_FILE, sources)
    return {"status": "registered", "cctv": entry}


@app.get("/api/cctv/sources")
def list_cctv_sources():
    return {"sources": _load_json(CCTV_FILE, [])}


@app.post("/api/cctv/poll/{cctv_id}")
def poll_cctv_frame(cctv_id: str):
    sources = _load_json(CCTV_FILE, [])
    target = next((s for s in sources if s["id"] == cctv_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="CCTV source not found")

    cap = cv2.VideoCapture(target["stream_url"])
    if not cap.isOpened():
        raise HTTPException(
            status_code=400,
            detail=f"Could not open stream/video: {target['stream_url']}",
        )

    success, frame = cap.read()
    cap.release()
    if not success or frame is None:
        raise HTTPException(status_code=500, detail="Failed to extract frame from stream")

    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode frame as JPEG")

    report = _record_report(
        image_bytes=encoded.tobytes(),
        lat=target["lat"],
        lng=target["lng"],
        source="cctv",
        road_name=target.get("road_name", "Unnamed Road"),
        camera_name=target["name"],
    )
    return {"status": "frame_processed", "report": report}


@app.get("/api/map-data")
def get_map_data():
    reports = _load_json(REPORTS_FILE, [])

    latest_by_location: Dict[str, Dict[str, Any]] = {}
    for r in reports:
        key = f"{round(r['lat'], 4)}_{round(r['lng'], 4)}"
        latest_by_location[key] = r

    active_zones = list(latest_by_location.values())

    road_segments = []
    for z in active_zones:
        delta = 0.0012
        road_segments.append(
            {
                "id": z["id"],
                "road_name": z["road_name"],
                "severity": z["severity"],
                "label": z["label"],
                "blue_color": z["blue_color"],
                "road_width": z["road_width"],
                "coords": [
                    [z["lat"] - delta, z["lng"] - delta],
                    [z["lat"] + delta, z["lng"] + delta],
                ],
            }
        )

    return {
        "total_reports": len(reports),
        "active_zones": active_zones,
        "road_segments": road_segments,
        "all_reports": reports[-50:],
    }
