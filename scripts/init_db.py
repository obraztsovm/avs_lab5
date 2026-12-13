#!/usr/bin/env python3
"""
Инициализация датасета: загружает изображения в PostgreSQL+pgvecto
"""
import os
import sys
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from app.ml_utils import embed_image
from app.db_utils import VectorDB, S3Storage
import json

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@postgres:5432/cats")
DATA_DIR = os.getenv("DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data", "cat_images"))
S3_ENDPOINT = os.environ["S3_ENDPOINT"]
S3_ACCESS_KEY = os.environ["S3_ACCESS_KEY"]
S3_SECRET_KEY = os.environ["S3_SECRET_KEY"]
S3_BUCKET = os.environ["S3_BUCKET"]
INIT_STATUS_FILE = Path(
    os.getenv("INIT_STATUS_FILE", "/status/init_status.json")
)


def update_status(
    is_running: bool,
    total: int,
    processed: int,
    failed: int
) -> None:
    status = {
        "is_running": is_running,
        "total": total,
        "processed": processed,
        "failed": failed
    }

    INIT_STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)

    temp_file = INIT_STATUS_FILE.with_suffix(".tmp")
    temp_file.write_text(json.dumps(status))
    temp_file.replace(INIT_STATUS_FILE)


def init_dataset() -> bool:
    data_dir = Path(DATA_DIR)

    image_extensions = {".jpg", ".jpeg", ".png"}
    image_files = sorted([
        f for f in data_dir.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    ])

    total = len(image_files)
    processed = 0
    failed = 0

    update_status(True, total, processed, failed)

    db = VectorDB(DATABASE_URL)

    try:
        if not image_files:
            return False

        db.connect()
        db.init_table()

        with db.conn.cursor() as cur:
            cur.execute("SELECT id FROM embeddings")
            existing_ids = {row[0] for row in cur.fetchall()}

        storage = S3Storage(
            S3_ENDPOINT,
            S3_ACCESS_KEY,
            S3_SECRET_KEY,
            S3_BUCKET
        )
        storage.ensure_bucket_exists()

        for img_id, image_path in enumerate(
            tqdm(image_files, desc="Loading images", unit="img")
        ):
            if img_id in existing_ids:
                processed += 1
                update_status(True, total, processed, failed)
                continue

            try:
                embedding = embed_image(str(image_path))
                storage.upload_image(str(image_path), str(img_id))
                db.insert_image(embedding, img_id)

                processed += 1

            except Exception as error:
                failed += 1
                print(f"Error loading {image_path}: {error}")
                return False

            finally:
                update_status(True, total, processed, failed)

        return True

    finally:
        db.close()
        update_status(False, total, processed, failed)


if __name__ == "__main__":
    success = init_dataset()
    sys.exit(0 if success else 1)
