import hashlib
import json
import os
import urllib.parse
from datetime import datetime, timezone

import boto3
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError

s3 = boto3.client("s3")
_mongo_client = None


def _get_collection():
    global _mongo_client
    mongo_uri = os.environ.get("MONGO_URI")
    if not mongo_uri:
        return None
    if _mongo_client is None:
        # Reuse client across warm Lambda invocations
        _mongo_client = MongoClient(mongo_uri, serverSelectionTimeoutMS=3000)
    db_name = os.environ.get("MONGO_DB_NAME", "invoice_lab")
    return _mongo_client[db_name]["invoices"]


def lambda_handler(event, _context):
    col = _get_collection()

    for record in event.get("Records", []):
        bucket = record["s3"]["bucket"]["name"]
        # S3 URL-encodes object keys in event notifications (spaces arrive as "+")
        key = urllib.parse.unquote_plus(record["s3"]["object"]["key"])
        size = record["s3"]["object"].get("size", 0)
        sequencer = record["s3"]["object"].get("sequencer", "")

        obj = s3.get_object(Bucket=bucket, Key=key)
        file_bytes = obj["Body"].read()
        file_hash = hashlib.sha256(file_bytes).hexdigest()

        print(
            json.dumps(
                {
                    "event": "s3_invoice_received",
                    "bucket": bucket,
                    "key": key,
                    "size": size,
                    "sequencer": sequencer,
                    "file_hash": file_hash,
                }
            )
        )

        if col is None:
            # Dry-run mode when MONGO_URI isn't set in Lambda env vars
            continue

        filename = os.path.basename(key)
        doc = {
            "file_hash": file_hash,
            "filename": filename,
            "s3_bucket": bucket,
            "s3_key": key,
            "status": "received_from_s3",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        try:
            col.insert_one(doc)
            print(json.dumps({"event": "invoice_recorded", "file_hash": file_hash}))
        except DuplicateKeyError:
            # S3 delivery is at-least-once; unique index keeps retries idempotent
            print(json.dumps({"event": "duplicate_skipped", "file_hash": file_hash}))

    return {"ok": True}