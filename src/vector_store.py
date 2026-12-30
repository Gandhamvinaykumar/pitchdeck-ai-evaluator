

import json
import numpy as np
from pathlib import Path

from src.embeddings import EmbeddingGenerator


class PitchDeckVectorStore:

    def __init__(self):

        self.embedding_generator = EmbeddingGenerator()

        self.database_path = Path("chroma_db")
        self.database_path.mkdir(
            parents=True,
            exist_ok=True
        )

        self.vectors_path = self.database_path / "vectors.npy"
        self.metadata_path = self.database_path / "metadata.json"

    def load_processed_files(self):

        processed_folder = Path("data/processed")
        all_slides = []

        for file_path in processed_folder.glob("*.json"):

            with open(file_path, "r", encoding="utf-8") as file:
                slides = json.load(file)

            all_slides.extend(slides)

        return all_slides

    def store_slides(self):

        slides = self.load_processed_files()

        if not slides:
            print("No processed slides found!")
            return

        valid_slides = [
            slide for slide in slides
            if slide["text"].strip()
        ]

        texts = [slide["text"] for slide in valid_slides]

        embeddings = self.embedding_generator.generate_embeddings(
            texts
        )

        vectors = np.array(embeddings, dtype=np.float32)

        metadata = [
            {
                "source_file": slide["source_file"],
                "slide_number": slide["slide_number"],
                "text": slide["text"]
            }
            for slide in valid_slides
        ]

        np.save(self.vectors_path, vectors)

        with open(
            self.metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(metadata, file, indent=4)

        print("\nVector storage successful!")
        print("Total stored slides:", len(metadata))
        print("Vector dimensions:", vectors.shape[1])

    def search(self, query, top_k=3):

        vectors = np.load(self.vectors_path)

        with open(
            self.metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        query_vector = np.array(
            self.embedding_generator.generate_embeddings(
                [query]
            )[0]
        )

        similarities = (
            vectors @ query_vector
        ) / (
            np.linalg.norm(vectors, axis=1)
            * np.linalg.norm(query_vector)
            + 1e-10
        )

        top_indices = np.argsort(similarities)[::-1][:top_k]

        return [
            {
                **metadata[index],
                "similarity": float(similarities[index])
            }
            for index in top_indices
        ]


if __name__ == "__main__":

    store = PitchDeckVectorStore()

    store.store_slides()



if __name__ == "__main__":
    store = PitchDeckVectorStore()

    results = store.search(
        "How does the company make money?",
        top_k=3
    )

    print("\nTop matching slides:\n")

    for result in results:
        print("File:", result["source_file"])
        print("Slide:", result["slide_number"])
        print("Similarity:", round(result["similarity"], 3))
        print("Text:", result["text"][:300])
        print("-" * 50)