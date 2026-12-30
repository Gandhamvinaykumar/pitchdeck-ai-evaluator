
from src.vector_store import PitchDeckVectorStore


class PitchDeckRetriever:

    def __init__(self):
        self.vector_store = PitchDeckVectorStore()

    def retrieve(self, query, top_k=3, source_file=None):
        results = self.vector_store.search(query, top_k=100)

        if source_file:
            results = [
                item for item in results
                if item["source_file"].lower() == source_file.lower()
            ]

        return results[:top_k]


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
