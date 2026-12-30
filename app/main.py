import hashlib
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    PermissionDeniedError,
    RateLimitError,
)

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from pymongo.errors import DuplicateKeyError, PyMongoError
from redis.exceptions import RedisError

from app.clients import (
    CACHE_TTL_SECONDS,
    ensure_indexes,
    invoices_col,
    mongo_client,
    redis_client,
)
from app.extractor import extract_invoice_from_file, find_total_mismatch
from app.s3_service import (
    PRESIGNED_EXPIRES_SECONDS,
    create_presigned_download_url,
    create_presigned_post_upload,
    create_presigned_put_url,
)
from app.schemas import (
    DownloadUrlResponse,
    ExtractedInvoice,
    InvoiceResponse,
    LLMUsage,
    PresignedPostResponse,
    PresignedPutResponse,
    PresignedUploadRequest,
)
MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB cap


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        ensure_indexes()
        print("[startup] MongoDB unique index on file_hash ready")
    except PyMongoError as err:
        print(f"[startup] warning — could not ensure indexes: {err}")
    yield


app = FastAPI(title="Invoice Extractor Lab", lifespan=lifespan)


def _cache_key(file_hash: str) -> str:
    return f"invoice:hash:{file_hash}"


def _doc_to_response(doc: dict, source: str) -> InvoiceResponse:
    return InvoiceResponse(
        id=str(doc["_id"]),
        file_hash=doc["file_hash"],
        filename=doc["filename"],
        source=source,
        invoice=ExtractedInvoice.model_validate(doc["invoice"]),
        validation_warning=doc.get("validation_warning"),
        created_at=doc["created_at"],
    )


def _try_cache_set(file_hash: str, payload: InvoiceResponse) -> None:
    try:
        redis_client.setex(_cache_key(file_hash), CACHE_TTL_SECONDS, payload.model_dump_json())
    except RedisError as err:
        print(f"[redis] cache write skipped: {err}")


@app.get("/health")
def health():
    mongo_ok = False
    redis_ok = False

    try:
        mongo_client.admin.command("ping")
        mongo_ok = True
    except PyMongoError as err:
        print(f"[health] mongo failed: {err}")

    try:
        redis_ok = bool(redis_client.ping())
    except RedisError as err:
        print(f"[health] redis failed: {err}")

    healthy = mongo_ok and redis_ok
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={
            "status": "ok" if healthy else "degraded",
            "services": {
                "mongo": "up" if mongo_ok else "down",
                "redis": "up" if redis_ok else "down",
            },
        },
    )


@app.post("/invoices/extract", response_model=InvoiceResponse)
def extract_invoice(file: UploadFile = File(...)):
    filename = file.filename or "upload"

    # Read 1 byte over the limit so oversized uploads are rejected before buffering everything
    file_bytes = file.file.read(MAX_FILE_BYTES + 1)
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(file_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 5 MB limit")

    file_hash = hashlib.sha256(file_bytes).hexdigest()

    # 1. Fast dedupe lookup in Redis (fail-open to MongoDB if Redis is down)
    try:
        cached = redis_client.get(_cache_key(file_hash))
        if cached:
            data = json.loads(cached)
            data["source"] = "redis-cache"
            return InvoiceResponse.model_validate(data)
    except (RedisError, json.JSONDecodeError, ValidationError) as err:
        print(f"[redis] cache read bypassed: {err}")

    # 2. Durable dedupe lookup in MongoDB
    existing = invoices_col.find_one({"file_hash": file_hash})
    if existing:
        resp = _doc_to_response(existing, source="mongo-dedupe")
        _try_cache_set(file_hash, resp)
        return resp

   
# 3. Extract structured invoice fields (OpenAI Responses API or local stub)
    try:
        invoice, llm_usage = extract_invoice_from_file(file_bytes, filename)
    except RateLimitError as err:
        raise HTTPException(
            status_code=429,
            detail="LLM rate limit reached after retries — try again shortly",
        ) from err
    except (AuthenticationError, PermissionDeniedError) as err:
        print(f"[openai] auth error: {err}")
        raise HTTPException(
            status_code=502,
            detail="LLM provider authentication failed — check OPENAI_API_KEY",
        ) from err
    except (APITimeoutError, APIConnectionError, APIStatusError) as err:
        print(f"[openai] upstream error: {err}")
        raise HTTPException(
            status_code=502,
            detail="LLM provider request failed — try again",
        ) from err
    except (ValueError, ValidationError) as err:
        raise HTTPException(status_code=422, detail=str(err)) from err

    warning = find_total_mismatch(invoice)
    doc = {
        "file_hash": file_hash,
        "filename": filename,
        "invoice": invoice.model_dump(mode="json"),
        "validation_warning": warning,
        "llm_usage": llm_usage.model_dump(mode="json"),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    # 4. Race-safe insert (unique index on file_hash catches simultaneous duplicate uploads)
    try:
        result = invoices_col.insert_one(doc)
        doc["_id"] = result.inserted_id
        resp = _doc_to_response(doc, source="extracted")
    except DuplicateKeyError:
        winner = invoices_col.find_one({"file_hash": file_hash})
        if not winner:
            raise HTTPException(status_code=500, detail="Duplicate record lookup failed")
        resp = _doc_to_response(winner, source="mongo-dedupe")

    _try_cache_set(file_hash, resp)
    return resp


@app.get("/invoices", response_model=list[InvoiceResponse])
def list_invoices(limit: int = Query(default=20, ge=1, le=100)):
    docs = invoices_col.find().sort("created_at", -1).limit(limit)
    return [_doc_to_response(doc, source="mongo-dedupe") for doc in docs]


@app.get("/invoices/{invoice_id}", response_model=InvoiceResponse)
def get_invoice(invoice_id: str):
    try:
        oid = ObjectId(invoice_id)
    except InvalidId as err:
        raise HTTPException(status_code=400, detail="Invalid invoice id") from err

    doc = invoices_col.find_one({"_id": oid})
    if not doc:
        raise HTTPException(status_code=404, detail="Invoice not found")

    return _doc_to_response(doc, source="mongo-dedupe")



@app.post("/invoices/upload-url", response_model=PresignedPutResponse)
def get_presigned_put_url(body: PresignedUploadRequest):
    try:
        return create_presigned_put_url(body.filename, body.content_type)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.post("/invoices/upload-post", response_model=PresignedPostResponse)
def get_presigned_post_upload(body: PresignedUploadRequest):
    try:
        return create_presigned_post_upload(body.filename, body.content_type)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.get("/invoices/download-url", response_model=DownloadUrlResponse)
def get_download_url(
    key: str = Query(min_length=1),
    filename: str | None = Query(default=None),
):
    try:
        url = create_presigned_download_url(key, download_filename=filename)
        return DownloadUrlResponse(
            key=key,
            url=url,
            expires_in=PRESIGNED_EXPIRES_SECONDS,
        )
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err