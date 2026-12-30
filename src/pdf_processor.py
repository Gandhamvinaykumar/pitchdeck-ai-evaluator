
import pymupdf
import json
from pathlib import Path


def extract_pitch_deck(pdf_path):

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    slides = []

    with pymupdf.open(pdf_path) as document:

        for page_number, page in enumerate(document, start=1): # type: ignore

            slide = {
                "slide_number": page_number,
                "text": page.get_text("text").strip(),
                "source_file": pdf_path.name
            }

            slides.append(slide)

    return slides


def process_all_pdfs():

    raw_folder = Path("data/raw")
    output_folder = Path("data/processed")

    output_folder.mkdir(parents=True, exist_ok=True)

    pdf_files = list(raw_folder.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in data/raw/")
        return

    for pdf_path in pdf_files:

        print(f"\nProcessing: {pdf_path.name}")

        slides = extract_pitch_deck(pdf_path)

        output_path = output_folder / f"{pdf_path.stem}.json"

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(slides, file, indent=4, ensure_ascii=False)

        print(f"Extracted {len(slides)} slides")
        print(f"Saved to: {output_path}")


if __name__ == "__main__":
    process_all_pdfs()