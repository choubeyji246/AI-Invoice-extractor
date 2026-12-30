from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator


# --- 1. Schema sent to OpenAI Structured Outputs (allows null, avoids guessing) ---
class LLMLineItem(BaseModel):
    description: str = Field(description="Line item name or service description.")
    quantity: float = Field(description="Quantity billed. Use 1 if unstated for a flat fee.")
    unit_price: float = Field(description="Price per unit, plain number without currency symbol.")
    total: float = Field(description="Line item total before or per line, plain number.")


class InvoiceLLMOutput(BaseModel):
    vendor_name: str | None = Field(
        description="Legal or trading name of the seller/vendor issuing the invoice. null if absent."
    )
    invoice_number: str | None = Field(
        description="Invoice identifier (e.g. INV-2026-0042). null if absent."
    )
    invoice_date: str | None = Field(
        description="Invoice issue date (NOT due date) in YYYY-MM-DD format. null if full date is absent."
    )
    currency: str | None = Field(
        description="3-letter ISO 4217 currency code (e.g. INR, USD, EUR). null if absent."
    )
    subtotal: float | None = Field(
        description="Subtotal before tax, plain number without commas or symbols. null if absent."
    )
    tax_amount: float | None = Field(
        description="Total tax amount (GST/VAT/sales tax). 0 if explicitly zero, null if unstated."
    )
    total_amount: float | None = Field(
        description="Final grand total due including tax, plain number. null if absent."
    )
    line_items: list[LLMLineItem] = Field(
        description="All itemized rows on the invoice. Empty list if none are listed."
    )


# --- 2. Strict domain & API models (enforced locally before saving to MongoDB) ---
class LineItem(BaseModel):
    description: str
    quantity: float = Field(gt=0)
    unit_price: float = Field(ge=0)
    total: float = Field(ge=0)


class ExtractedInvoice(BaseModel):
    vendor_name: str
    invoice_number: str
    invoice_date: date
    currency: str = Field(default="INR", min_length=3, max_length=3)
    subtotal: float = Field(ge=0)
    tax_amount: float = Field(default=0.0, ge=0)
    total_amount: float = Field(ge=0)
    line_items: list[LineItem] = Field(default_factory=list)

    @field_validator("currency")
    @classmethod
    def uppercase_currency(cls, value: str) -> str:
        return value.strip().upper()


class LLMUsage(BaseModel):
    provider: Literal["openai", "local-stub"]
    model: str
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    input_mode: Literal["text", "pdf-file", "image"] = "text"


class InvoiceResponse(BaseModel):
    id: str
    file_hash: str
    filename: str
    source: Literal["extracted", "redis-cache", "mongo-dedupe"]
    invoice: ExtractedInvoice
    validation_warning: str | None = None
    llm_usage: LLMUsage | None = None  # optional so Day 1 MongoDB records still load cleanly
    created_at: str

    class PresignedUploadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=200)
    content_type: str


class PresignedPutResponse(BaseModel):
    bucket: str
    key: str
    method: Literal["PUT"]
    url: str
    headers: dict[str, str]
    expires_in: int


class PresignedPostResponse(BaseModel):
    bucket: str
    key: str
    method: Literal["POST"]
    url: str
    fields: dict[str, str]
    max_bytes: int
    expires_in: int


class DownloadUrlResponse(BaseModel):
    key: str
    url: str
    expires_in: int