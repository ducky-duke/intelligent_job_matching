"""Text extraction from PDF or image bytes via OpenRouter.

Everything goes through the LLM: PDFs via the `file` content block and
images via the `image_url` content block. No local OCR.
"""
from __future__ import annotations

import base64
import hashlib
import logging

from src.llm import chat

logger = logging.getLogger(__name__)

PDF_EXTS = (".pdf",)
IMAGE_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

EXTRACT_PROMPT = (
    "Extract ALL text from this document verbatim. Preserve the original "
    "wording, reading order, and line breaks. Do not summarize, paraphrase, "
    "translate, or add commentary. Output plain text only — no markdown."
)

# Short stable fingerprint — used as part of cache keys so edits to the
# extraction prompt automatically invalidate any prior cached outputs.
EXTRACT_PROMPT_HASH = hashlib.sha256(EXTRACT_PROMPT.encode()).hexdigest()[:12]


def extract_text(data: bytes, filename: str) -> str:
    if not data:
        raise ValueError(f"{filename or 'file'} is empty")

    name = (filename or "").lower()
    if name.endswith(PDF_EXTS):
        attachment = _pdf_attachment(data, filename)
    else:
        mime = next(
            (m for ext, m in IMAGE_MIME_BY_EXT.items() if name.endswith(ext)),
            None,
        )
        if mime is None:
            raise ValueError(
                f"Unsupported file type: {filename}. Use PDF, PNG, JPG, or WEBP."
            )
        attachment = _image_attachment(data, mime)

    return _extract_via_llm(attachment)


def _pdf_attachment(content: bytes, filename: str) -> dict:
    b64 = base64.b64encode(content).decode("ascii")
    return {
        "type": "file",
        "file": {
            "filename": filename or "document.pdf",
            "file_data": f"data:application/pdf;base64,{b64}",
        },
    }


def _image_attachment(content: bytes, mime: str) -> dict:
    b64 = base64.b64encode(content).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def _extract_via_llm(attachment: dict) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": EXTRACT_PROMPT},
                attachment,
            ],
        }
    ]
    try:
        return chat(messages).content
    except Exception as exc:
        raise ValueError(f"Could not extract text: {exc}") from exc
