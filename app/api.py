from flask import Flask, request, jsonify

import os
import base64
from io import BytesIO
from PIL import Image
from app.db_utils import VectorDB, S3Storage
from app.ml_utils import embed_image
import json
from pathlib import Path

app = Flask(__name__)

DATABASE_URL = os.environ["DATABASE_URL"]
S3_ENDPOINT = os.environ["S3_ENDPOINT"]
S3_ACCESS_KEY = os.environ["S3_ACCESS_KEY"]
S3_SECRET_KEY = os.environ["S3_SECRET_KEY"]
S3_BUCKET = os.environ["S3_BUCKET"]
INIT_STATUS_FILE = Path(
    os.getenv("INIT_STATUS_FILE", "/status/init_status.json")
)

@app.route("/similar", methods=["POST"])
def similar():
    if "image" not in request.files:
        return jsonify({"error": "Image is required"}), 400

    image = Image.open(request.files["image"]).convert("RGB")
    embedding = embed_image(image)

    db = VectorDB(DATABASE_URL)
    storage = S3Storage(
        S3_ENDPOINT,
        S3_ACCESS_KEY,
        S3_SECRET_KEY,
        S3_BUCKET
    )

    results = []

    try:
        for img_id, distance in db.find_similar(embedding, limit=5):
            similar_image = storage.download_image(str(img_id))

            buffer = BytesIO()
            similar_image.save(buffer, format="JPEG")

            results.append({
                "id": img_id,
                "distance": float(distance),
                "image": base64.b64encode(
                    buffer.getvalue()
                ).decode("utf-8")
            })
    finally:
        db.close()

    return jsonify({"results": results})

@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return jsonify({"error": "Image is required"}), 400

    image = Image.open(request.files["image"]).convert("RGB")
    embedding = embed_image(image)

    db = VectorDB(DATABASE_URL)
    storage = S3Storage(
        S3_ENDPOINT,
        S3_ACCESS_KEY,
        S3_SECRET_KEY,
        S3_BUCKET
    )

    try:
        db.connect()

        with db.conn.cursor() as cur:
            cur.execute("LOCK TABLE embeddings IN SHARE ROW EXCLUSIVE MODE")
            cur.execute("SELECT COALESCE(MAX(id), -1) + 1 FROM embeddings")
            img_id = cur.fetchone()[0]

        buffer = BytesIO()
        image.save(buffer, format="JPEG")
        buffer.seek(0)

        storage.upload_image(buffer, str(img_id))
        db.insert_image(embedding, img_id)
    finally:
        db.close()

    return jsonify({"id": img_id, "status": "uploaded"}), 201

@app.route("/init-status", methods=["GET"])
def init_status():
    if not INIT_STATUS_FILE.exists():
        return jsonify({
            "is_running": False,
            "total": 0,
            "processed": 0,
            "failed": 0
        })

    with INIT_STATUS_FILE.open("r") as file:
        status = json.load(file)

    return jsonify(status)

@app.route("/stats", methods=["GET"])
def stats():
    db = VectorDB(DATABASE_URL)

    try:
        db.connect()

        with db.conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM embeddings;")
            total = cur.fetchone()[0]
    finally:
        db.close()

    return jsonify({"total": total})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
