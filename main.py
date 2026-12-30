
from pathlib import Path

from src.pdf_processor import process_all_pdfs
from src.vector_store import PitchDeckVectorStore
from src.evaluator import PitchDeckEvaluator


def main():
    print("=" * 60)
    print("AI-POWERED PITCH DECK EVALUATOR")
    print("=" * 60)

    raw_folder = Path("data/raw")

    if not raw_folder.exists():
        raise FileNotFoundError("data/raw folder not found.")

    pdf_files = list(raw_folder.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError("No PDF files found.")

    print(f"\nFound {len(pdf_files)} PDF files.")

    # Step 1: Extract PDF text
    print("\n[1/4] Processing PDF files...")
    process_all_pdfs()

    # Step 2: Create NumPy vector index
    print("\n[2/4] Building vector index...")
    vector_store = PitchDeckVectorStore()
    vector_store.store_slides()

    # Step 3: Initialize evaluator
    print("\n[3/4] Initializing evaluator...")
    evaluator = PitchDeckEvaluator()

    # Step 4: Evaluate decks
    print("\n[4/4] Evaluating pitch decks...")
    evaluator.run()

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("Check results/evaluations/ for JSON reports.")
    print("=" * 60)


if __name__ == "__main__":
    main()
