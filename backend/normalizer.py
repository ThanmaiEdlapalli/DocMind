
from typing import Any
import logging
import os

import numpy as np
from rapidocr import RapidOCR
from backend.cleaner import clean_normalized_elements
from backend.models import BoundingBox, NormalizedElement

from docling_core.types.doc import (
    TextItem,
    SectionHeaderItem,
    ListItem,
    TableItem,
    PictureItem,
    CodeItem,
)


# ============================================================
# CONFIGURATION
# ============================================================

logger = logging.getLogger(__name__)

DEBUG_EXTRACTION = (
    os.getenv("DOCMIND_DEBUG_EXTRACTION", "false").lower()
    == "true"
)


# ============================================================
# 1. IDENTIFY DOCUMENT ELEMENT TYPE
# ============================================================

def get_element_type(item) -> str:
    """Identify the type of element extracted by Docling."""

    if isinstance(item, SectionHeaderItem):
        return "heading"

    if isinstance(item, TextItem):
        return "text"

    if isinstance(item, ListItem):
        return "list"

    if isinstance(item, TableItem):
        return "table"

    if isinstance(item, PictureItem):
        return "picture"

    if isinstance(item, CodeItem):
        return "code"

    return "unknown"


# ============================================================
# 2. EXTRACT TABLE CONTENT
# ============================================================

# ============================================================
# 2. EXTRACT TABLE CONTENT - RAW DIAGNOSTICS
# ============================================================

def extract_table_content(
    item: TableItem,
    document,
) -> str:

    rows = item.data.num_rows
    columns = item.data.num_cols
    table_cells = item.data.table_cells

    print("\n========== RAW DOCLING TABLE DIAGNOSTICS ==========")
    print(f"Table dimensions: {rows} rows x {columns} columns")
    print(f"Total cells: {len(table_cells)}")

    for index, cell in enumerate(table_cells):

        print(
            f"\nCell #{index}"
            f"\n  Text: {cell.text!r}"
            f"\n  Start row: {cell.start_row_offset_idx}"
            f"\n  Start column: {cell.start_col_offset_idx}"
            f"\n  Row span: {cell.row_span}"
            f"\n  Column span: {cell.col_span}"
        )

    print("\n========== DOCLING ORIGINAL MARKDOWN ==========")

    original_markdown = item.export_to_markdown(doc=document)
    print(original_markdown)

    print("========== END RAW TABLE DIAGNOSTICS ==========\n")

    # Keep the current reconstruction logic unchanged for now.
    if rows <= 0 or columns <= 0 or not table_cells:
        return original_markdown

    grid = [
        ["" for _ in range(columns)]
        for _ in range(rows)
    ]

    for cell in table_cells:

        row = cell.start_row_offset_idx
        column = cell.start_col_offset_idx
        text = str(cell.text or "").strip()

        if not (0 <= row < rows and 0 <= column < columns):
            continue

        if grid[row][column] and text:
            grid[row][column] += " " + text
        else:
            grid[row][column] = text

    markdown_rows = []

    for row_index, row in enumerate(grid):

        escaped_cells = [
            text.replace("\n", " ")
                .replace("\r", " ")
                .replace("|", "\\|")
                .strip()
            for text in row
        ]

        markdown_rows.append(
            "| " + " | ".join(escaped_cells) + " |"
        )

        if row_index == 0:
            markdown_rows.append(
                "| " + " | ".join(["---"] * columns) + " |"
            )

    return "\n".join(markdown_rows)


# ============================================================
# 3. EXTRACT PICTURE CONTENT USING OCR
# ============================================================

def extract_picture_content(
    item: PictureItem,
    document,
    ocr_engine,
) -> tuple[str, dict[str, Any]]:
    """
    Extract searchable text from a picture using RapidOCR.
    """

    image = item.get_image(document)

    if image is None:
        return "", {
            "ocr_used": True,
            "ocr_status": "image_unavailable",
            "ocr_confidences": [],
        }

    result = ocr_engine(np.array(image))

    if result is None:
        return "", {
            "ocr_used": True,
            "ocr_status": "no_result",
            "ocr_confidences": [],
        }

    recognized_texts = getattr(result, "txts", None) or []
    scores = getattr(result, "scores", None) or []

    text_parts = []
    confidences = []

    for index, recognized_text in enumerate(recognized_texts):

        text = str(recognized_text).strip()

        if not text:
            continue

        text_parts.append(text)

        if index < len(scores):
            confidences.append(float(scores[index]))

    content = "\n".join(text_parts)

    status = "success" if content else "no_text_detected"

    metadata = {
        "ocr_used": True,
        "ocr_status": status,
        "ocr_confidences": confidences,
        "ocr_text_count": len(text_parts),
    }

    if confidences:
        metadata["ocr_average_confidence"] = (
            sum(confidences) / len(confidences)
        )

        metadata["ocr_min_confidence"] = min(confidences)

    if DEBUG_EXTRACTION:
        logger.debug(
            "Picture OCR | Status: %s | Text count: %s",
            status,
            len(text_parts),
        )

    return content, metadata


# ============================================================
# 4. NORMALIZE DOCLING DOCUMENT
# ============================================================

def normalize_document(
    document,
) -> list[NormalizedElement]:
    """
    Convert Docling document elements into DocMind's
    standardized NormalizedElement representation.
    """

    elements: list[NormalizedElement] = []

    # Initialize OCR only when pictures are present.
    has_pictures = any(
        isinstance(item, PictureItem)
        for item, _ in document.iterate_items()
    )

    ocr_engine = RapidOCR() if has_pictures else None

    # Process document elements.
    for item, level in document.iterate_items():

        element_type = get_element_type(item)

        picture_metadata: dict[str, Any] = {}

        # Extract content according to element type.
        if isinstance(item, TableItem):

            content = extract_table_content(
                item,
                document,
            )

        elif isinstance(item, PictureItem):

            content, picture_metadata = extract_picture_content(
                item,
                document,
                ocr_engine,
            )

        else:

            content = getattr(item, "text", "") or ""

        # Extract page number and bounding-box coordinates.
        page = None
        coordinates = None

        if item.prov:

            provenance = item.prov[0]

            page = provenance.page_no

            bbox = provenance.bbox

            coordinates = BoundingBox(
                x0=bbox.l,
                y0=bbox.b,
                x1=bbox.r,
                y1=bbox.t,
            )

        # Build metadata.
        metadata: dict[str, Any] = {
            "content_layer": (
                str(item.content_layer)
                if hasattr(item, "content_layer")
                else None
            ),
            "hierarchy_level": level,
        }

        metadata.update(picture_metadata)

        # Preserve table structure information.
        structure: dict[str, Any] = {}

        if isinstance(item, TableItem):

            structure = {
                "rows": item.data.num_rows,
                "columns": item.data.num_cols,
            }

        # Create normalized element.
        element = NormalizedElement(
            type=element_type,
            content=content,
            page=page,
            coordinates=coordinates,
            metadata=metadata,
            structure=structure,
        )

        elements.append(element)

    if DEBUG_EXTRACTION:
        logger.debug(
            "Document normalization completed. Elements: %s",
            len(elements),
        )

    return elements
