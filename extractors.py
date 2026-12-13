
# extractors.py

import easyocr
import numpy as np

from PIL import Image
from pypdf import PdfReader
from docx import Document


# Initialize EasyOCR once
ocr_reader = easyocr.Reader(['en'], gpu=False)


# --------------------------------
# PDF TEXT EXTRACTION
# --------------------------------

def extract_pdf_text(file):

    pdf_reader = PdfReader(file)

    extracted_text = ""

    for page_number, page in enumerate(pdf_reader.pages):

        page_text = page.extract_text() or ""

        # If PDF page has no extractable text,
        # use OCR on that page.
        if not page_text.strip():

            # Import PyMuPDF only when OCR is needed
            import fitz

            pdf_document = fitz.open(
                stream=file.getvalue(),
                filetype="pdf"
            )

            pdf_page = pdf_document[page_number]

            pix = pdf_page.get_pixmap(
                matrix=fitz.Matrix(2, 2),
                alpha=False
            )

            image = np.frombuffer(
                pix.samples,
                dtype=np.uint8
            ).reshape(pix.height, pix.width, 3)

            results = ocr_reader.readtext(image)

            page_text = "\n".join(
                [result[1] for result in results]
            )

            pdf_document.close()

        extracted_text += (
            f"\nPage {page_number + 1}\n{page_text}\n"
        )

    return extracted_text


# --------------------------------
# DOCX TEXT EXTRACTION
# --------------------------------

def extract_docx_text(file):

    document = Document(file)

    extracted_text = ""

    # Extract paragraphs
    for paragraph in document.paragraphs:

        extracted_text += paragraph.text + "\n"

    # Extract tables
    for table in document.tables:

        for row in table.rows:

            row_text = [
                cell.text for cell in row.cells
            ]

            extracted_text += (
                " | ".join(row_text) + "\n"
            )

    return extracted_text


# --------------------------------
# IMAGE TEXT EXTRACTION
# --------------------------------

def extract_image_text(file):

    image = Image.open(file).convert("RGB")

    image_array = np.array(image)

    results = ocr_reader.readtext(image_array)

    extracted_text = "\n".join(
        [result[1] for result in results]
    )

    return extracted_text
