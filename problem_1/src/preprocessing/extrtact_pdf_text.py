"""
Script: extract_pdf_text.py

Purpose:
This script extracts textual content from the IIT Jodhpur PDF
documents used in the assignment dataset.

The goal is to convert PDF files into plain text format so that
the text can later be cleaned, tokenized and used to train the
Word2Vec models.

Only the textual content of the PDF pages is extracted. Images,
tables formatting and other layout elements are ignored since
they are not useful for language modeling.

Author: Kapil
"""

import pdfplumber
from pathlib import Path


# ------------------------------------------------------------------
# Step 1: Define input and output directories
# ------------------------------------------------------------------

RAW_PDF_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/extracted")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------
# Step 2: Function to extract text from a PDF
# ------------------------------------------------------------------

def extract_text_from_pdf(pdf_path):
    """
    Reads a PDF file and extracts all textual content page by page.

    Parameters
    ----------
    pdf_path : Path
        Path to the input PDF file.

    Returns
    -------
    str
        Combined text extracted from the entire document.
    """

    extracted_text = []

    # open the pdf using pdfplumber
    with pdfplumber.open(pdf_path) as pdf:

        # iterate through all pages
        for page_number, page in enumerate(pdf.pages):

            page_text = page.extract_text()

            if page_text:
                extracted_text.append(page_text)

    return "\n".join(extracted_text)


# ------------------------------------------------------------------
# Step 3: Process all PDF files
# ------------------------------------------------------------------

def process_all_pdfs():

    pdf_files = list(RAW_PDF_DIR.glob("*.pdf"))

    for pdf_file in pdf_files:

        print(f"Processing: {pdf_file.name}")

        text = extract_text_from_pdf(pdf_file)

        output_file = OUTPUT_DIR / f"{pdf_file.stem}.txt"

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(text)

        print(f"Saved extracted text -> {output_file}")


# ------------------------------------------------------------------
# Step 4: Run the script
# ------------------------------------------------------------------

if __name__ == "__main__":
    process_all_pdfs()