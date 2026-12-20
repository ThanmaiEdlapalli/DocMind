import re
from collections import Counter

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.models import NormalizedElement


# ============================================================
# CONFIGURATION
# ============================================================

MAX_TEXT_CHUNK_SIZE = 1500
TEXT_CHUNK_OVERLAP = 150


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=MAX_TEXT_CHUNK_SIZE,
    chunk_overlap=TEXT_CHUNK_OVERLAP,
)


# ============================================================
# LOGICAL BOUNDARY PATTERN
# ============================================================

# Detect lines such as:
#
# TEST CASE 1: Standard Extraction Baseline
# TEST CASE 2: Two-Column / Asymmetric Sidebar Layout
# TEST CASE 10: Comprehensive Stress Test
#
# ^ and $ ensure that we only treat a complete line
# as a logical TEST CASE boundary.

TEST_CASE_PATTERN = re.compile(
    r"^\s*(TEST CASE\s+\d+\s*:.*)$",
    re.IGNORECASE | re.MULTILINE,
)


# ============================================================
# METADATA
# ============================================================

def create_metadata(
    elements: list[NormalizedElement],
    section: str | None,
    chunk_type: str,
) -> dict:

    pages = sorted(
        {
            element.page
            for element in elements
            if element.page is not None
        }
    )

    element_types = sorted(
        {
            element.type
            for element in elements
        }
    )

    metadata = {
        "pages": pages,
        "element_types": element_types,
        "chunk_type": chunk_type,
    }

    if section:
        metadata["section"] = section

    return metadata


# ============================================================
# TEXT CHUNK CREATION
# ============================================================

def create_text_chunk(
    elements: list[NormalizedElement],
    section: str | None,
) -> list[Document]:

    content_parts = []

    # --------------------------------------------------------
    # Add section context
    # --------------------------------------------------------

    if section:
        content_parts.append(
            f"Section: {section}"
        )

    # --------------------------------------------------------
    # Add element content
    # --------------------------------------------------------

    for element in elements:

        content = element.content.strip()

        if content:
            content_parts.append(content)

    content = "\n\n".join(content_parts)

    if not content.strip():
        return []

    # --------------------------------------------------------
    # Small enough → one semantic chunk
    # --------------------------------------------------------

    if len(content) <= MAX_TEXT_CHUNK_SIZE:

        return [
            Document(
                page_content=content,
                metadata=create_metadata(
                    elements,
                    section,
                    "text",
                ),
            )
        ]

    # --------------------------------------------------------
    # Large content → recursive splitting
    # --------------------------------------------------------

    split_texts = text_splitter.split_text(
        content
    )

    documents = []

    for index, text in enumerate(
        split_texts,
        start=1,
    ):

        documents.append(
            Document(
                page_content=text,
                metadata={
                    **create_metadata(
                        elements,
                        section,
                        "text",
                    ),
                    "part": index,
                    "total_parts": len(split_texts),
                },
            )
        )

    return documents


# ============================================================
# SPECIAL CHUNK CREATION
# ============================================================

def create_special_chunk(
    element: NormalizedElement,
    section: str | None,
) -> Document | None:

    if not element.content.strip():
        return None

    # --------------------------------------------------------
    # Determine chunk type
    # --------------------------------------------------------

    if element.type == "table":
        chunk_type = "table"

    elif element.type == "code":
        chunk_type = "code"

    elif element.type == "list":
        chunk_type = "list"

    else:
        chunk_type = element.type

    # --------------------------------------------------------
    # Build content
    # --------------------------------------------------------

    content = element.content.strip()

    if section:
        content = (
            f"Section: {section}\n\n"
            f"{content}"
        )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = create_metadata(
        [element],
        section,
        chunk_type,
    )

    # --------------------------------------------------------
    # Table metadata
    # --------------------------------------------------------

    if element.type == "table":

        metadata["rows"] = (
            element.structure.get("rows")
        )

        metadata["columns"] = (
            element.structure.get("columns")
        )
        
    if element.type == "picture":
        metadata["ocr_used"] = element.metadata.get("ocr_used", False)
        metadata["ocr_status"] = element.metadata.get("ocr_status")
        metadata["ocr_confidences"] = element.metadata.get(
            "ocr_confidences", []
        )
        metadata["ocr_text_count"] = element.metadata.get(
            "ocr_text_count", 0
        )

        if "ocr_average_confidence" in element.metadata:
            metadata["ocr_average_confidence"] = (
                element.metadata["ocr_average_confidence"]
            )

        if "ocr_min_confidence" in element.metadata:
            metadata["ocr_min_confidence"] = (
                element.metadata["ocr_min_confidence"]
            )

    return Document(
        page_content=content,
        metadata=metadata,
    )


# ============================================================
# TEST CASE DETECTION
# ============================================================

def find_test_case_boundaries(
    content: str,
) -> list[tuple[int, int, str]]:

    """
    Find logical TEST CASE boundaries inside
    a text element.

    Returns:

        [
            (
                start_position,
                end_position,
                test_case_title
            ),
            ...
        ]
    """

    boundaries = []

    for match in TEST_CASE_PATTERN.finditer(
        content
    ):

        boundaries.append(
            (
                match.start(),
                match.end(),
                match.group(1).strip(),
            )
        )

    return boundaries


# ============================================================
# TEXT ELEMENT PROCESSING
# ============================================================

def process_text_element(
    element: NormalizedElement,
    current_text_elements: list[
        tuple[NormalizedElement, str]
    ],
    current_section: str | None,
    flush_text,
):
    """
    Process a text/list element while respecting
    TEST CASE logical boundaries.

    Returns:
        updated current_section
    """

    content = element.content.strip()

    if not content:
        return current_section

    boundaries = find_test_case_boundaries(
        content
    )

    # --------------------------------------------------------
    # No TEST CASE boundary
    # --------------------------------------------------------

    if not boundaries:

        current_text_elements.append(
            (
                element,
                content,
            )
        )

        return current_section

    # --------------------------------------------------------
    # There is at least one TEST CASE boundary
    # --------------------------------------------------------

    position = 0

    for index, (
        start,
        end,
        test_case_title,
    ) in enumerate(boundaries):

        # ----------------------------------------------------
        # Content before TEST CASE
        # ----------------------------------------------------

        before = content[
            position:start
        ].strip()

        if before:

            current_text_elements.append(
                (
                    element,
                    before,
                )
            )

            flush_text()

        else:

            if current_text_elements:

                flush_text()

        # ----------------------------------------------------
        # Start new TEST CASE section
        # ----------------------------------------------------

        current_section = (
            test_case_title
        )

        # ----------------------------------------------------
        # Content after TEST CASE title
        # ----------------------------------------------------

        next_start = end

        if index + 1 < len(boundaries):

            next_boundary_start = boundaries[
                index + 1
            ][0]

            test_case_content = content[
                next_start:next_boundary_start
            ].strip()

        else:

            test_case_content = content[
                next_start:
            ].strip()

        # ----------------------------------------------------
        # Keep TEST CASE title inside chunk
        # ----------------------------------------------------

        if test_case_content:

            combined_content = (
                f"{test_case_title}\n\n"
                f"{test_case_content}"
            )

        else:

            combined_content = (
                test_case_title
            )

        current_text_elements.append(
            (
                element,
                combined_content,
            )
        )

        # ----------------------------------------------------
        # Flush before next TEST CASE
        # ----------------------------------------------------

        if index + 1 < len(boundaries):

            flush_text()

        position = (
            boundaries[index + 1][0]
            if index + 1 < len(boundaries)
            else len(content)
        )

    return current_section


# ============================================================
# TEXT CHUNK CREATION USING CONTENT OVERRIDES
# ============================================================

def create_text_chunk_from_items(
    items: list[
        tuple[NormalizedElement, str]
    ],
    section: str | None,
) -> list[Document]:

    if not items:
        return []

    content_parts = []
    elements = []

    # --------------------------------------------------------
    # Get first actual content
    #
    # items[0] is:
    #
    # (NormalizedElement, "actual text")
    #
    # Therefore items[0][1] gives us the text.
    # --------------------------------------------------------

    first_content = items[0][1].strip()

    # --------------------------------------------------------
    # Add section context only when the first content
    # is not already the section title.
    #
    # This prevents:
    #
    # Section: TEST CASE 1...
    #
    # TEST CASE 1...
    #
    # --------------------------------------------------------

    if section:

        if first_content.lower() != section.lower():

            content_parts.append(
                f"Section: {section}"
            )

    # --------------------------------------------------------
    # Add actual content
    # --------------------------------------------------------

    for element, content in items:

        content = content.strip()

        if content:

            content_parts.append(
                content
            )

            elements.append(
                element
            )

    # --------------------------------------------------------
    # Combine content
    # --------------------------------------------------------

    content = "\n\n".join(
        content_parts
    )

    if not content.strip():
        return []

    # --------------------------------------------------------
    # Small enough → one semantic chunk
    # --------------------------------------------------------

    if len(content) <= MAX_TEXT_CHUNK_SIZE:

        return [
            Document(
                page_content=content,
                metadata=create_metadata(
                    elements,
                    section,
                    "text",
                ),
            )
        ]

    # --------------------------------------------------------
    # Large → recursive splitting
    # --------------------------------------------------------

    split_texts = text_splitter.split_text(
        content
    )

    documents = []

    for index, text in enumerate(
        split_texts,
        start=1,
    ):

        documents.append(
            Document(
                page_content=text,
                metadata={
                    **create_metadata(
                        elements,
                        section,
                        "text",
                    ),
                    "part": index,
                    "total_parts": len(
                        split_texts
                    ),
                },
            )
        )

    return documents


# ============================================================
# CHUNK EVALUATION
# ============================================================

def evaluate_chunks(
    chunks: list[Document],
    elements: list[NormalizedElement],
) -> None:

    print()
    print("=" * 68)
    print(
        "                 DOCMIND CHUNK EVALUATION"
    )
    print("=" * 68)

    # ========================================================
    # ELEMENT SUMMARY
    # ========================================================

    element_counts = Counter(
        element.type
        for element in elements
    )

    print()
    print("ELEMENT SUMMARY")
    print("-" * 68)

    print(
        f"Total normalized elements : {len(elements)}"
    )

    for element_type, count in sorted(
        element_counts.items()
    ):

        print(
            f"  {element_type:<24}: {count}"
        )

    # ========================================================
    # CHUNK SUMMARY
    # ========================================================

    chunk_counts = Counter(
        chunk.metadata.get(
            "chunk_type",
            "unknown",
        )
        for chunk in chunks
    )

    print()
    print("CHUNK SUMMARY")
    print("-" * 68)

    print(
        f"Total chunks              : {len(chunks)}"
    )

    for chunk_type, count in sorted(
        chunk_counts.items()
    ):

        print(
            f"  {chunk_type:<24}: {count}"
        )

    # ========================================================
    # PAGE BOUNDARY CHECK
    # ========================================================

    cross_page_chunks = []

    for chunk in chunks:

        pages = chunk.metadata.get(
            "pages",
            [],
        )

        if len(pages) > 1:

            cross_page_chunks.append(
                chunk
            )

    print()
    print("PAGE BOUNDARY CHECK")
    print("-" * 68)

    if cross_page_chunks:

        print(
            f"[REVIEW] Cross-page chunks : "
            f"{len(cross_page_chunks)}"
        )

        for chunk in cross_page_chunks:

            chunk_id = chunk.metadata.get(
                "chunk_id",
                "unknown",
            )

            pages = chunk.metadata.get(
                "pages",
                [],
            )

            section = chunk.metadata.get(
                "section",
                "None",
            )

            print(
                f"  {chunk_id} -> "
                f"pages {pages} | "
                f"section: {section}"
            )

    else:

        print(
            "[PASS] No cross-page chunks detected"
        )

    # ========================================================
    # LOGICAL TEST CASE CHECK
    # ========================================================

    print()
    print("LOGICAL TEST CASE CHECK")
    print("-" * 68)

    logical_boundary_issues = []

    for chunk in chunks:

        content = chunk.page_content

        matches = TEST_CASE_PATTERN.findall(
            content
        )

        if len(matches) > 1:

            logical_boundary_issues.append(
                (
                    chunk,
                    matches,
                )
            )

    if logical_boundary_issues:

        print(
            f"[REVIEW] Chunks containing "
            f"multiple TEST CASE boundaries : "
            f"{len(logical_boundary_issues)}"
        )

        for chunk, matches in (
            logical_boundary_issues
        ):

            print(
                f"  {chunk.metadata.get('chunk_id')} "
                f"-> {len(matches)} test cases"
            )

    else:

        print(
            "[PASS] No logical TEST CASE "
            "boundary leakage detected"
        )

    # ========================================================
    # NOISE CHECK
    # ========================================================

    print()
    print("NOISE CHECK")
    print("-" * 68)

    noise_keywords = [
        "RUNNING HEADER NOISE",
        "RUNNING FOOTER NOISE",
    ]

    noisy_chunks = []

    for chunk in chunks:

        content = chunk.page_content

        if any(
            keyword in content
            for keyword in noise_keywords
        ):

            noisy_chunks.append(
                chunk
            )

    if noisy_chunks:

        print(
            f"[REVIEW] Possible noisy chunks : "
            f"{len(noisy_chunks)}"
        )

        for chunk in noisy_chunks:

            print(
                f"  {chunk.metadata.get('chunk_id')}"
            )

    else:

        print(
            "[PASS] No obvious header/footer noise"
        )

    # ========================================================
    # EMPTY CHUNK CHECK
    # ========================================================

    print()
    print("EMPTY CHUNK CHECK")
    print("-" * 68)

    empty_chunks = [
        chunk
        for chunk in chunks
        if not chunk.page_content.strip()
    ]

    if empty_chunks:

        print(
            f"[FAIL] Empty chunks detected : "
            f"{len(empty_chunks)}"
        )

    else:

        print(
            "[PASS] No empty chunks"
        )

    # ========================================================
    # TABLE CHECK
    # ========================================================

    table_chunks = [
        chunk
        for chunk in chunks
        if chunk.metadata.get(
            "chunk_type"
        ) == "table"
    ]

    print()
    print("TABLE CHECK")
    print("-" * 68)

    if table_chunks:

        print(
            f"[PASS] Tables preserved as "
            f"special chunks : {len(table_chunks)}"
        )

        for chunk in table_chunks:

            rows = chunk.metadata.get(
                "rows",
                "?",
            )

            columns = chunk.metadata.get(
                "columns",
                "?",
            )

            print(
                f"  {chunk.metadata.get('chunk_id')} "
                f"-> {rows} rows x "
                f"{columns} columns"
            )

    else:

        print(
            "[REVIEW] No table chunks detected"
        )

    # ========================================================
    # PICTURE CHECK
    # ========================================================

    # ========================================================
    # PICTURE CHECK
    # ========================================================

    picture_count = element_counts.get("picture", 0)

    picture_chunks = [
        chunk
        for chunk in chunks
        if chunk.metadata.get("chunk_type") == "picture"
    ]

    searchable_picture_chunks = [
        chunk
        for chunk in picture_chunks
        if chunk.page_content.strip()
    ]

    print()
    print("PICTURE CHECK")
    print("-" * 68)

    print(f"Pictures detected: {picture_count}")
    print(f"Picture chunks created: {len(picture_chunks)}")
    print(
        f"Picture chunks with searchable text: "
        f"{len(searchable_picture_chunks)}"
    )

    if len(searchable_picture_chunks) == picture_count:
        print("[PASS] Every detected picture has searchable text")
    elif searchable_picture_chunks:
        print("[REVIEW] Some pictures have no searchable text")
    elif picture_count:
        print("[REVIEW] No searchable picture text was produced")
    else:
        print("[PASS] No pictures detected")
    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 68)
    print(
        "                  EVALUATION COMPLETE"
    )
    print("=" * 68)
    print()


# ============================================================
# MAIN CHUNK CREATION
# ============================================================

def create_chunks(
    elements: list[NormalizedElement],
) -> list[Document]:

    chunks: list[Document] = []

    # --------------------------------------------------------
    # Store:
    #
    # (element, actual_content_to_use)
    #
    # This allows us to split one PDF text element when
    # it contains multiple TEST CASE boundaries.
    # --------------------------------------------------------

    current_text_elements: list[
        tuple[NormalizedElement, str]
    ] = []

    current_section: str | None = None

    # --------------------------------------------------------
    # Flush accumulated text
    # --------------------------------------------------------

    def flush_text():

        nonlocal current_text_elements

        if current_text_elements:

            chunks.extend(
                create_text_chunk_from_items(
                    current_text_elements,
                    current_section,
                )
            )

            current_text_elements = []

    # ========================================================
    # PROCESS ELEMENTS
    # ========================================================

    for element in elements:

        # ====================================================
        # HEADING
        # ====================================================

        if element.type == "heading":

            # Previous section ends here.
            flush_text()

            current_section = (
                element.content.strip()
            )

        # ====================================================
        # NORMAL TEXT / LIST
        # ====================================================

        elif element.type in {
            "text",
            "list",
        }:

            current_section = (
                process_text_element(
                    element,
                    current_text_elements,
                    current_section,
                    flush_text,
                )
            )

        # ====================================================
        # TABLE / CODE
        # ====================================================

        elif element.type in {
            "table",
            "code",
        }:

            # Never merge previous text with
            # a table/code block.
            flush_text()

            special_chunk = create_special_chunk(
                element,
                current_section,
            )

            if special_chunk:

                chunks.append(
                    special_chunk
                )

        # ====================================================
        # PICTURE
        # ====================================================

        elif element.type == "picture":
            flush_text()

            picture_chunk = create_special_chunk(
                element,
                current_section,
            )

            if picture_chunk:
                chunks.append(picture_chunk)
        # ====================================================
        # UNKNOWN
        # ====================================================

        else:

            if element.content.strip():

                current_text_elements.append(
                    (
                        element,
                        element.content.strip(),
                    )
                )

    # ========================================================
    # FINAL FLUSH
    # ========================================================

    flush_text()

    # ========================================================
    # STABLE CHUNK IDs
    # ========================================================

    for index, chunk in enumerate(
        chunks,
        start=1,
    ):

        chunk.metadata[
            "chunk_id"
        ] = f"chunk-{index:04d}"

    # ========================================================
    # EVALUATE
    # ========================================================

    evaluate_chunks(
        chunks,
        elements,
    )

    return chunks