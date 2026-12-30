
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:

    def __init__(self):

        print("Loading embedding model...")

        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        print("Embedding model loaded successfully!")

    def generate_embeddings(self, texts):

        embeddings = self.model.encode(
            texts,
            show_progress_bar=True
        )

        return embeddings.tolist()


if __name__ == "__main__":

    generator = EmbeddingGenerator()

    sample_texts = [
        "Airbnb is a platform for booking accommodation.",
        "Buffer is a social media management platform."
    ]

    vectors = generator.generate_embeddings(sample_texts)

    print("Number of embeddings:", len(vectors))
    print("Vector dimensions:", len(vectors[0]))
