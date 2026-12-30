import os

from dotenv import load_dotenv
from pymongo import MongoClient
from redis import Redis

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "invoice_lab")
REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))

mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
db = mongo_client[MONGO_DB_NAME]
invoices_col = db["invoices"]

redis_client = Redis.from_url(
    REDIS_URL,
    decode_responses=True,
    socket_connect_timeout=2,
    socket_timeout=2,
)


def ensure_indexes() -> None:
    invoices_col.create_index("file_hash", unique=True)