from typing import List, Tuple, Optional, Union

import boto3
import psycopg2
import numpy as np
from PIL import Image
from botocore.exceptions import ClientError
from typing import List, Tuple, Optional, Union, BinaryIO
from io import BytesIO

class VectorDB:

    def __init__(self, db_url: str):
        self.db_url = db_url
        self.conn = None

    def connect(self):
        if self.conn is None:
            self.conn = psycopg2.connect(self.db_url)

    def init_table(self):
        """Создаёт таблицу и индекс для pgvector"""
        if self.conn is None:
            self.connect()
        cur = self.conn.cursor()
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                id SERIAL PRIMARY KEY,
                embedding vector(1280) NOT NULL,
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        
        cur.execute(
            """
            DO $$
            BEGIN
              IF NOT EXISTS (
                SELECT 1 FROM pg_indexes WHERE indexname = 'idx_embedding'
              ) THEN
                CREATE INDEX idx_embedding ON embeddings USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
              END IF;
            END
            $$;
            """
        )
        self.conn.commit()
        cur.close()

    def insert_image(self, embedding: np.ndarray, id: int):
        if self.conn is None:
            self.connect()
        cur = self.conn.cursor()
        emb_str = "[" + ",".join(map(str, embedding.tolist())) + "]"
        cur.execute(
            "INSERT INTO embeddings (id, embedding) VALUES (%s, %s);",
            (id, emb_str),
        )
        self.conn.commit()
        cur.close()

    def find_similar(self, query_embedding: np.ndarray, limit: int = 5) -> List[Tuple]:
        if self.conn is None:
            self.connect()
        cur = self.conn.cursor()
        emb_str = "[" + ",".join(map(str, query_embedding.tolist())) + "]"
        cur.execute(
            "SELECT id, embedding <=> %s as distance FROM embeddings ORDER BY distance LIMIT %s;",
            (emb_str, limit),
        )
        rows = cur.fetchall()
        cur.close()
        return rows

    def close(self):
        if self.conn:
            self.conn.close()
            self.conn = None


class S3Storage:
    def __init__(
            self,
            endpoint: str,
            access_key: str,
            secret_key: str,
            bucket: str
    ) -> None:
        self.endpoint = endpoint
        self.bucket = bucket

        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key
        )

    def ensure_bucket_exists(self) -> None:
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError as error:
            if error.response["Error"]["Code"] in ("404", "NoSuchBucket", "NotFound"):
                self.client.create_bucket(Bucket=self.bucket)
            else:
                raise

    def upload_image(
            self,
            image_file: Union[str, BinaryIO],
            object_name: str
    ) -> str:
        if isinstance(image_file, str):
            self.client.upload_file(
                image_file, self.bucket, object_name
            )
        else:
            self.client.upload_fileobj(
                image_file, self.bucket, object_name
            )

        return f"{self.endpoint.rstrip('/')}/{self.bucket}/{object_name}"

    def download_image(self, object_name: str) -> Image.Image:
        response = self.client.get_object(
            Bucket=self.bucket,
            Key=object_name
        )

        with response["Body"] as body:
            image_data = body.read()

        return Image.open(BytesIO(image_data)).convert("RGB")

    def list_images(self, prefix: str = "") -> List[str]:
        images: List[str] = []

        paginator = self.client.get_paginator("list_objects_v2")

        for page in paginator.paginate(
                Bucket=self.bucket,
                Prefix=prefix
        ):
            for obj in page.get("Contents", []):
                images.append(obj["Key"])

        return images
