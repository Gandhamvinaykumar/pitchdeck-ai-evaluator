
from src.vector_store import PitchDeckVectorStore


class PitchDeckRetriever:

    def __init__(self):
        self.vector_store = PitchDeckVectorStore()

    def retrieve(self, query, top_k=5, source_file=None):
        """
        Retrieve the most relevant slides using semantic similarity.

        Args:
            query: Search question or evaluation criterion.
            top_k: Maximum number of slides to retrieve.
            source_file: Optional pitch deck filename.

        Returns:
            List of relevant slides ranked by similarity.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        # Pass deck filter directly to vector store.
        results = self.vector_store.search(
            query=query.strip(),
            top_k=top_k,
            source_file=source_file
        )

        return results


if __name__ == "__main__":

    retriever = PitchDeckRetriever()

    query = "How does the company generate revenue?"

    decks = [
        "airbnb-original-deck-2008.pdf",
        "buffer-pitch-deck.pdf"
    ]

    for deck in decks:

        print("\n" + "=" * 60)
        print(f"DECK FILE: {deck}")
        print("=" * 60)

        results = retriever.retrieve(
            query=query,
            top_k=3,
            source_file=deck
        )

        if not results:
            print("No matching slides found.")
            continue

        for result in results:

            print(f"\nFile name: {result['source_file']}")
            print(f"Slide number: {result['slide_number']}")
            print(f"Similarity: {result['similarity']:.3f}")
            print(f"Slide content:\n{result['text'][:300]}")
            print("-" * 60)
