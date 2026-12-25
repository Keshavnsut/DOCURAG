from dataclasses import dataclass
import re
import unicodedata
from io import BytesIO

import pymupdf
from docx import Document


@dataclass(frozen=True)
class PageText:
    text: str
    page_number: int | None


@dataclass(frozen=True)
class TextChunk:
    ordinal: int
    content: str
    page_number: int | None


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n"))
    lines = [re.sub(r"[\t\f\v ]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_document(filename: str, content: bytes) -> tuple[list[PageText], int]:
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix == "pdf":
        with pymupdf.open(stream=content, filetype="pdf") as document:
            pages = []
            for index, page in enumerate(document, start=1):
                blocks = [
                    str(block[4]).strip()
                    for block in page.get_text("blocks")
                    if len(block) > 4 and str(block[4]).strip()
                ]
                pages.append(PageText(clean_text("\n\n".join(blocks)), index))
            return pages, document.page_count

    if suffix == "docx":
        document = Document(BytesIO(content))
        sections = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        sections.extend(
            " | ".join(cell.text.strip() for cell in row.cells)
            for table in document.tables
            for row in table.rows
        )
        return [PageText(clean_text("\n\n".join(sections)), None)], 0

    if suffix in {"txt", "md"}:
        text = content.decode("utf-8-sig", errors="replace")
        return [PageText(clean_text(text), None)], 0

    raise ValueError("Supported formats are .pdf, .docx, .txt, and .md.")


def _split_long_block(text: str, limit: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?。！？])\s+", text)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > limit:
            words = sentence.split()
            fragments: list[str] = []
            fragment = ""
            for word in words:
                if len(word) > limit:
                    if fragment:
                        fragments.append(fragment)
                        fragment = ""
                    fragments.extend(word[index : index + limit] for index in range(0, len(word), limit))
                    continue
                proposed = f"{fragment} {word}".strip()
                if len(proposed) > limit and fragment:
                    fragments.append(fragment)
                    fragment = word
                else:
                    fragment = proposed
            if fragment:
                fragments.append(fragment)
        else:
            fragments = [sentence]
        for fragment in fragments:
            proposed = f"{current} {fragment}".strip()
            if len(proposed) > limit and current:
                pieces.append(current)
                current = fragment
            else:
                current = proposed
    if current:
        pieces.append(current)
    return pieces


def chunk_document(pages: list[PageText], chunk_size: int, overlap: int) -> list[TextChunk]:
    chunks: list[TextChunk] = []

    def add(text: str, page_number: int | None) -> None:
        normalized = re.sub(r"\s+", " ", text).strip()
        if normalized:
            chunks.append(TextChunk(len(chunks) + 1, normalized, page_number))

    for page in pages:
        if not page.text.strip():
            continue
        blocks = [
            block.strip()
            for block in re.split(r"(?m)\n\s*\n|(?=^#{1,6}\s)", page.text)
            if block.strip()
        ]
        current = ""
        for block in blocks:
            fragments = _split_long_block(block, chunk_size) if len(block) > chunk_size else [block]
            for fragment in fragments:
                proposed = f"{current}\n{fragment}".strip() if current else fragment
                if len(proposed) <= chunk_size:
                    current = proposed
                    continue
                if current:
                    add(current, page.page_number)
                    carry = current[-overlap:] if overlap else ""
                    if carry and " " in carry:
                        carry = carry.split(" ", 1)[-1]
                    carry_size = chunk_size - len(fragment) - 1
                    if len(carry) > carry_size:
                        carry = carry[-carry_size:] if carry_size > 0 else ""
                    current = f"{carry} {fragment}".strip() if carry else fragment
                else:
                    current = fragment
        if current:
            add(current, page.page_number)

    return chunks
