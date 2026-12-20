from docling.document_converter import DocumentConverter

pdf_path = "docmind_test.pdf"

converter = DocumentConverter()
result = converter.convert(pdf_path)
document = result.document

print("=" * 80)
print("DOCMIND - DOCLING DOCUMENT INSPECTION")
print("=" * 80)

print("\nTOTAL PAGES:", len(document.pages))

table_count = 0
picture_count = 0
text_count = 0
header_count = 0
list_count = 0
code_count = 0


for item, level in document.iterate_items():

    item_type = type(item).__name__

    print("\n" + "=" * 80)
    print("ITEM TYPE:", item_type)
    print("LEVEL:", level)
    print("=" * 80)

    # --------------------------------------------------
    # 1. BASIC OBJECT INFORMATION
    # --------------------------------------------------

    print("\n[1] OBJECT TYPE")
    print(type(item))

    # --------------------------------------------------
    # 2. COMMON METADATA
    # --------------------------------------------------

    print("\n[2] COMMON METADATA")

    if hasattr(item, "label"):
        print("label:", item.label)

    if hasattr(item, "content_layer"):
        print("content_layer:", item.content_layer)

    if hasattr(item, "prov"):
        print("provenance:", item.prov)

    if hasattr(item, "source"):
        print("source:", item.source)

    # --------------------------------------------------
    # 3. TEXT INFORMATION
    # --------------------------------------------------

    if hasattr(item, "text"):

        print("\n[3] TEXT")
        print(item.text[:1000])

    # --------------------------------------------------
    # 4. CAPTIONS
    # --------------------------------------------------

    if hasattr(item, "caption_text"):

        print("\n[4] CAPTION TEXT")
        print(item.caption_text)

    # --------------------------------------------------
    # 5. TABLE INSPECTION
    # --------------------------------------------------

    if item_type == "TableItem":

        table_count += 1

        print("\n" + "#" * 80)
        print("TABLE INSPECTION")
        print("#" * 80)

        print("\n[5.1] TABLE DATA")
        print(item.data)

        print("\n[5.2] TABLE PROVENANCE")
        print(item.prov)

        print("\n[5.3] TABLE CAPTION")
        print(item.caption_text)

        print("\n[5.4] TABLE CHILDREN")
        print(item.children)

        print("\n[5.5] TABLE REFERENCES")
        print(item.references)

        # Try structured exports
        print("\n[5.6] MARKDOWN REPRESENTATION")

        try:
            print(item.export_to_markdown())
        except Exception as e:
            print("Markdown export failed:", e)

        print("\n[5.7] HTML REPRESENTATION")

        try:
            print(item.export_to_html())
        except Exception as e:
            print("HTML export failed:", e)

        print("\n[5.8] DATAFRAME REPRESENTATION")

        try:
            dataframe = item.export_to_dataframe()
            print(dataframe)
        except Exception as e:
            print("DataFrame export failed:", e)

        print("\n[5.9] OTSL REPRESENTATION")

        try:
            print(item.export_to_otsl())
        except Exception as e:
            print("OTSL export failed:", e)

    # --------------------------------------------------
    # 6. PICTURE INSPECTION
    # --------------------------------------------------

    elif item_type == "PictureItem":

        picture_count += 1

        print("\n" + "#" * 80)
        print("PICTURE INSPECTION")
        print("#" * 80)

        print("\n[6.1] IMAGE")
        print(item.image)

        print("\n[6.2] PROVENANCE")
        print(item.prov)

        print("\n[6.3] CAPTION")
        print(item.caption_text)

        print("\n[6.4] REFERENCES")
        print(item.references)

    # --------------------------------------------------
    # 7. OTHER ELEMENT COUNTS
    # --------------------------------------------------

    elif item_type == "TextItem":
        text_count += 1

    elif item_type == "SectionHeaderItem":
        header_count += 1

    elif item_type == "ListItem":
        list_count += 1

    elif item_type == "CodeItem":
        code_count += 1


# ======================================================
# FINAL SUMMARY
# ======================================================

print("\n\n" + "=" * 80)
print("DOCUMENT ELEMENT SUMMARY")
print("=" * 80)

print("Pages:", len(document.pages))
print("Text items:", text_count)
print("Section headers:", header_count)
print("List items:", list_count)
print("Code items:", code_count)
print("Tables:", table_count)
print("Pictures:", picture_count)

print("\nInspection complete.")