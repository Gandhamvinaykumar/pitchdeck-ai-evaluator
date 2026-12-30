
import json
from pathlib import Path

import numpy as np

from src.embeddings import EmbeddingGenerator


class PitchDeckVectorStore:

    def __init__(self):
        self.embedding_generator = EmbeddingGenerator()

        # Custom NumPy vector database
        self.database_path = Path("vector_store")
        self.database_path.mkdir(parents=True, exist_ok=True)

        self.vectors_path = self.database_path / "vectors.npy"
        self.metadata_path = self.database_path / "metadata.json"

    def load_processed_files(self):
        """Load extracted slides from all processed JSON files."""

        processed_folder = Path("data/processed")

        if not processed_folder.exists():
            raise FileNotFoundError(
                "data/processed folder does not exist."
            )

        all_slides = []

        for file_path in sorted(processed_folder.glob("*.json")):

            with open(file_path, "r", encoding="utf-8") as file:
                slides = json.load(file)

            if not isinstance(slides, list):
                raise ValueError(
                    f"Invalid slide data in {file_path}"
                )

            all_slides.extend(slides)

        return all_slides

    def store_slides(self):
        """Generate embeddings and save vectors and metadata."""

        slides = self.load_processed_files()

        if not slides:
            raise ValueError("No processed slides found.")

        valid_slides = [
            slide for slide in slides
            if isinstance(slide.get("text"), str)
            and slide["text"].strip()
        ]

        if not valid_slides:
            raise ValueError("No slides contain extractable text.")

        texts = [slide["text"] for slide in valid_slides]

        embeddings = self.embedding_generator.generate_embeddings(texts)

        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if len(vectors) != len(valid_slides):
            raise ValueError(
                "Number of embeddings does not match slide count."
            )

        metadata = []

        for slide in valid_slides:

            metadata.append({
                "source_file": slide["source_file"],
                "slide_number": int(slide["slide_number"]),
                "text": slide["text"]
            })

        np.save(self.vectors_path, vectors)

        with open(
            self.metadata_path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(metadata, file, indent=4, ensure_ascii=False)

        print("\nVector storage successful!")
        print("Total stored slides:", len(metadata))
        print("Vector dimensions:", vectors.shape[1])
        print("Database location:", self.database_path)

    def search(self, query, top_k=5, source_file=None):
        """
        Search semantically relevant slides.

        source_file optionally restricts results to one deck.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k is not None:
            if not isinstance(top_k, int) or top_k <= 0:
                raise ValueError("top_k must be a positive integer.")

        if not self.vectors_path.exists():
            raise FileNotFoundError(
                "Vector index not found. Run store_slides() first."
            )

        if not self.metadata_path.exists():
            raise FileNotFoundError(
                "Metadata not found. Run store_slides() first."
            )

        vectors = np.load(self.vectors_path)

        with open(
            self.metadata_path,
            "r",
            encoding="utf-8"
        ) as file:
            metadata = json.load(file)

        if len(vectors) != len(metadata):
            raise ValueError(
                "Vector count and metadata count do not match."
            )

        if len(metadata) == 0:
            return []

        # Filter by deck before ranking.
        indices = np.arange(len(metadata))

        if source_file is not None:
            indices = np.array([
                i for i, item in enumerate(metadata)
                if item["source_file"].lower()
                == source_file.lower()
            ], dtype=int)

        if len(indices) == 0:
            return []

        selected_vectors = vectors[indices]

        query_embedding = np.asarray(
            self.embedding_generator.generate_embeddings(
                [query.strip()]
            )[0],
            dtype=np.float32
        )

        if selected_vectors.shape[1] != len(query_embedding):
            raise ValueError("Query and stored embedding dimensions differ.")

        # Cosine similarity
        denominator = (
            np.linalg.norm(selected_vectors, axis=1)
            * np.linalg.norm(query_embedding)
            + 1e-10
        )

        similarities = (
            selected_vectors @ query_embedding
        ) / denominator

        ranked_positions = np.argsort(similarities)[::-1]

        if top_k is not None:
            ranked_positions = ranked_positions[:top_k]

        results = []

        for position in ranked_positions:

            original_index = int(indices[position])

            results.append({
                **metadata[original_index],
                "similarity": float(similarities[position])
            })

        return results


if __name__ == "__main__":

    store = PitchDeckVectorStore()

    store.store_slides()

    results = store.search(
        query="How does the company make money?",
        top_k=3,
        source_file="airbnb-original-deck-2008.pdf"
    )

    print("\nTop matching slides:\n")

    for result in results:

        print("File:", result["source_file"])
        print("Slide:", result["slide_number"])
        print("Similarity:", round(result["similarity"], 3))
        print("Text:", result["text"][:300])
        print("-" * 50)
