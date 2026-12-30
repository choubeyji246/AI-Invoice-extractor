import os
import re
import uuid

import boto3
from botocore.config import Config

AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "")
S3_UPLOAD_PREFIX = os.getenv("S3_UPLOAD_PREFIX", "raw/").lstrip("/")
PRESIGNED_EXPIRES_SECONDS = int(os.getenv("PRESIGNED_EXPIRES_SECONDS", "300"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "text/plain",
    "image/png",
    "image/jpeg",
}

_s3_client = None


def _get_s3_client():
    global _s3_client
    if _s3_client is None:
        _s3_client = boto3.client(
            "s3",
            region_name=AWS_REGION,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "virtual"},
            ),
        )
    return _s3_client


def _require_bucket() -> str:
    if not S3_BUCKET_NAME:
        raise ValueError("S3_BUCKET_NAME is not configured in .env")
    return S3_BUCKET_NAME


def _build_object_key(filename: str) -> str:
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(filename))
    prefix = S3_UPLOAD_PREFIX if S3_UPLOAD_PREFIX.endswith("/") else f"{S3_UPLOAD_PREFIX}/"
    return f"{prefix}{uuid.uuid4().hex}-{safe_name}"


def create_presigned_put_url(filename: str, content_type: str) -> dict:
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise ValueError(
            f"Unsupported content_type '{content_type}'. Allowed: {sorted(ALLOWED_CONTENT_TYPES)}"
        )

    bucket = _require_bucket()
    key = _build_object_key(filename)
    url = _get_s3_client().generate_presigned_url(
        ClientMethod="put_object",
        Params={
            "Bucket": bucket,
            "Key": key,
            "ContentType": content_type,
        },
        ExpiresIn=PRESIGNED_EXPIRES_SECONDS,
    )
    return {
        "bucket": bucket,
        "key": key,
        "method": "PUT",
        "url": url,
        "headers": {"Content-Type": content_type},
        "expires_in": PRESIGNED_EXPIRES_SECONDS,
    }


def create_presigned_post_upload(filename: str, content_type: str) -> dict:
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise ValueError(
            f"Unsupported content_type '{content_type}'. Allowed: {sorted(ALLOWED_CONTENT_TYPES)}"
        )

    bucket = _require_bucket()
    key = _build_object_key(filename)
    # Any key added to Fields should also appear inside Conditions
    post = _get_s3_client().generate_presigned_post(
        Bucket=bucket,
        Key=key,
        Fields={"Content-Type": content_type},
        Conditions=[
            {"Content-Type": content_type},
            ["content-length-range", 1, MAX_UPLOAD_BYTES],
        ],
        ExpiresIn=PRESIGNED_EXPIRES_SECONDS,
    )
    return {
        "bucket": bucket,
        "key": key,
        "method": "POST",
        "url": post["url"],
        "fields": post["fields"],
        "max_bytes": MAX_UPLOAD_BYTES,
        "expires_in": PRESIGNED_EXPIRES_SECONDS,
    }


def create_presigned_download_url(key: str, download_filename: str | None = None) -> str:
    bucket = _require_bucket()
    params = {"Bucket": bucket, "Key": key}
    if download_filename:
        safe_name = os.path.basename(download_filename).replace('"', "")
        params["ResponseContentDisposition"] = f'attachment; filename="{safe_name}"'

    return _get_s3_client().generate_presigned_url(
        ClientMethod="get_object",
        Params=params,
        ExpiresIn=PRESIGNED_EXPIRES_SECONDS,
    )