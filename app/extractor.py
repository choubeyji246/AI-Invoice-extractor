import base64
import io
import os
import re
import time
from datetime import date

from openai import OpenAI
from pypdf import PdfReader

from app.schemas import ExtractedInvoice, InvoiceLLMOutput, LineItem, LLMUsage

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}
IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}

# Standard short-context rates in USD per 1M tokens: (input, cached_input, output)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
}

SYSTEM_PROMPT = (
    "You are an accurate accounts-payable invoice extraction assistant. "
    "Extract only values explicitly stated in the provided invoice document. "
    "If a field is missing or unreadable, return null instead of guessing. "
    "Use plain numbers with no currency symbols or thousands separators, and "
    "convert full dates to YYYY-MM-DD."
)

_openai_client: OpenAI | None = None


def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is missing in .env (or set USE_OPENAI=false)")
        # Explicit timeout + 2 SDK transport retries on 429 / 5xx / connection errors
        _openai_client = OpenAI(api_key=api_key, timeout=60.0, max_retries=2)
    return _openai_client


def _estimate_cost_usd(
    model: str,
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
) -> float:
    rates = MODEL_PRICING_PER_1M.get(model)
    if not rates:
        return 0.0
    in_rate, cached_rate, out_rate = rates
    uncached_input = max(0, input_tokens - cached_tokens)
    cost = (
        uncached_input * in_rate
        + cached_tokens * cached_rate
        + output_tokens * out_rate
    ) / 1_000_000
    return round(cost, 8)


def _extract_extension(filename: str) -> str:
    _, dot, ext = filename.lower().rpartition(".")
    return f".{ext}" if dot else ""


def _read_text_locally(file_bytes: bytes, ext: str) -> str:
    if ext == ".txt":
        raw = file_bytes.decode("utf-8", errors="replace")
    elif ext == ".pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        raw = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        return ""
    return raw.replace("\r\n", "\n").replace("\r", "\n").strip()


def _to_strict_invoice(parsed: InvoiceLLMOutput) -> ExtractedInvoice:
    missing = [
        name
        for name, val in [
            ("vendor_name", parsed.vendor_name),
            ("invoice_number", parsed.invoice_number),
            ("invoice_date", parsed.invoice_date),
            ("subtotal", parsed.subtotal),
            ("total_amount", parsed.total_amount),
        ]
        if val is None or (isinstance(val, str) and not val.strip())
    ]
    if missing:
        raise ValueError(f"Invoice is missing required fields: {', '.join(missing)}")

    return ExtractedInvoice(
        vendor_name=parsed.vendor_name.strip(),
        invoice_number=parsed.invoice_number.strip(),
        invoice_date=date.fromisoformat(parsed.invoice_date.strip()),
        currency=(parsed.currency or "INR").strip().upper(),
        subtotal=parsed.subtotal,
        tax_amount=parsed.tax_amount if parsed.tax_amount is not None else 0.0,
        total_amount=parsed.total_amount,
        line_items=[
            LineItem(
                description=item.description.strip(),
                quantity=item.quantity,
                unit_price=item.unit_price,
                total=item.total,
            )
            for item in parsed.line_items
        ],
    )


def _extract_with_openai(
    file_bytes: bytes,
    filename: str,
    ext: str,
) -> tuple[ExtractedInvoice, LLMUsage]:
    client = _get_openai_client()
    model = os.getenv("OPENAI_MODEL", "gpt-6-luna").strip()

    user_content: list[dict] = [
        {"type": "input_text", "text": "Extract the structured invoice fields from this document."}
    ]

    if ext in IMAGE_MIME_TYPES:
        b64 = base64.b64encode(file_bytes).decode("ascii")
        user_content.append(
            {
                "type": "input_image",
                "image_url": f"data:{IMAGE_MIME_TYPES[ext]};base64,{b64}",
                "detail": "auto",
            }
        )
        input_mode = "image"
    else:
        local_text = _read_text_locally(file_bytes, ext)
        if len(local_text) >= 30:
            user_content.append({"type": "input_text", "text": local_text})
            input_mode = "text"
        elif ext == ".pdf":
            # Scanned/image-only PDF: send raw PDF directly via Responses API input_file
            b64 = base64.b64encode(file_bytes).decode("ascii")
            user_content.append(
                {
                    "type": "input_file",
                    "filename": filename,
                    "file_data": f"data:application/pdf;base64,{b64}",
                    "detail": "auto",
                }
            )
            input_mode = "pdf-file"
        else:
            raise ValueError("Uploaded text file has no readable invoice content")

    started = time.perf_counter()
    # Keep system instructions separate and omit temperature/top_p while reasoning != "none"
    response = client.responses.parse(
        model=model,
        reasoning={"effort": "low"},
        max_output_tokens=2048,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        text_format=InvoiceLLMOutput,
    )
    latency_ms = round((time.perf_counter() - started) * 1000, 1)

    if response.status != "completed":
        incomplete_info = getattr(response, "incomplete_details", None)
        raise ValueError(
            f"OpenAI extraction did not complete (status={response.status}, details={incomplete_info})"
        )

    parsed = response.output_parsed
    if parsed is None:
        raise ValueError("OpenAI returned no structured invoice output (possible refusal or empty output)")

    usage_obj = response.usage
    input_tokens = getattr(usage_obj, "input_tokens", 0) or 0
    output_tokens = getattr(usage_obj, "output_tokens", 0) or 0
    in_details = getattr(usage_obj, "input_tokens_details", None)
    out_details = getattr(usage_obj, "output_tokens_details", None)
    cached_tokens = getattr(in_details, "cached_tokens", 0) or 0
    reasoning_tokens = getattr(out_details, "reasoning_tokens", 0) or 0

    llm_usage = LLMUsage(
        provider="openai",
        model=model,
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        estimated_cost_usd=_estimate_cost_usd(model, input_tokens, cached_tokens, output_tokens),
        latency_ms=latency_ms,
        input_mode=input_mode,
    )

    print(
        f"[openai] model={model} mode={input_mode} in={input_tokens} "
        f"(cached={cached_tokens}) out={output_tokens} (reasoning={reasoning_tokens}) "
        f"cost=${llm_usage.estimated_cost_usd:.6f} latency={latency_ms}ms"
    )

    return _to_strict_invoice(parsed), llm_usage


# --- Fallback Day 1 local stub (used only when USE_OPENAI=false) ---
def _find_required(pattern: str, text: str, label: str) -> str:
    match = re.search(pattern, text, flags=re.MULTILINE | re.IGNORECASE)
    if not match:
        raise ValueError(f"Missing required field: {label}")
    return match.group(1).strip()


def _parse_amount(raw: str) -> float:
    return float(raw.replace(",", "").strip())


def _extract_with_stub(file_bytes: bytes, ext: str) -> tuple[ExtractedInvoice, LLMUsage]:
    raw_text = _read_text_locally(file_bytes, ext)
    if not raw_text:
        raise ValueError("Local stub requires readable .txt or text-based .pdf (enable USE_OPENAI=true for scans/images)")

    started = time.perf_counter()
    vendor_name = _find_required(r"^Vendor:\s*(.+)$", raw_text, "Vendor")
    invoice_number = _find_required(r"^Invoice No:\s*(.+)$", raw_text, "Invoice No")
    date_str = _find_required(r"^Date:\s*(\d{4}-\d{2}-\d{2})$", raw_text, "Date (YYYY-MM-DD)")
    currency_match = re.search(r"^Currency:\s*([A-Za-z]{3})$", raw_text, flags=re.MULTILINE | re.IGNORECASE)
    currency = currency_match.group(1).strip().upper() if currency_match else "INR"
    subtotal = _parse_amount(_find_required(r"^Subtotal:\s*([\d.,]+)$", raw_text, "Subtotal"))
    tax_match = re.search(r"^Tax:\s*([\d.,]+)$", raw_text, flags=re.MULTILINE | re.IGNORECASE)
    tax_amount = _parse_amount(tax_match.group(1)) if tax_match else 0.0
    total_amount = _parse_amount(_find_required(r"^Total:\s*([\d.,]+)$", raw_text, "Total"))

    line_items: list[LineItem] = []
    item_pattern = r"^Item:\s*(.+?)\s*\|\s*([\d.]+)\s*\|\s*([\d.,]+)\s*\|\s*([\d.,]+)$"
    for match in re.finditer(item_pattern, raw_text, flags=re.MULTILINE | re.IGNORECASE):
        line_items.append(
            LineItem(
                description=match.group(1).strip(),
                quantity=_parse_amount(match.group(2)),
                unit_price=_parse_amount(match.group(3)),
                total=_parse_amount(match.group(4)),
            )
        )

    invoice = ExtractedInvoice(
        vendor_name=vendor_name,
        invoice_number=invoice_number,
        invoice_date=date.fromisoformat(date_str),
        currency=currency,
        subtotal=subtotal,
        tax_amount=tax_amount,
        total_amount=total_amount,
        line_items=line_items,
    )
    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    return invoice, LLMUsage(provider="local-stub", model="regex-stub", latency_ms=latency_ms)


def extract_invoice_from_file(
    file_bytes: bytes,
    filename: str,
) -> tuple[ExtractedInvoice, LLMUsage]:
    ext = _extract_extension(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    use_openai = os.getenv("USE_OPENAI", "true").strip().lower() == "true"
    if use_openai:
        return _extract_with_openai(file_bytes, filename, ext)
    return _extract_with_stub(file_bytes, ext)


def find_total_mismatch(invoice: ExtractedInvoice) -> str | None:
    expected = round(invoice.subtotal + invoice.tax_amount, 2)
    actual = round(invoice.total_amount, 2)
    if abs(expected - actual) > 0.05:
        return f"Subtotal + Tax ({expected:.2f}) does not match Total ({actual:.2f})"
    return None