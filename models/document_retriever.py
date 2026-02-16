"""Document Retriever using MiniLM for semantic document embeddings."""

import numpy as np
from typing import List, Optional
from sentence_transformers import SentenceTransformer

from config import DOCUMENT_MODEL


class DocumentRetriever:
    """
    Creates document embeddings using MiniLM.

    Model: sentence-transformers/all-MiniLM-L6-v2 (22MB)
    - Optimized for semantic similarity search
    - Creates high-quality embeddings for documents
    """

    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the Document Retriever.

        Args:
            model_name: HuggingFace model name (defaults to config setting)
        """
        self.model_name = model_name or DOCUMENT_MODEL
        self.model = None
        self._loaded = False

    def load(self) -> None:
        """Load the sentence transformer model."""
        if self._loaded:
            return

        print(f"Loading Document Retriever model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        self._loaded = True
        print("Document Retriever loaded successfully")

    def encode_documents(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Encode multiple documents into embeddings.

        Args:
            texts: List of document texts
            show_progress: Whether to show progress bar

        Returns:
            Array of normalized embedding vectors
        """
        if not self._loaded:
            self.load()

        # Encode all documents
        embeddings = self.model.encode(
            texts,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        return embeddings

    def encode_single(self, text: str) -> np.ndarray:
        """
        Encode a single document into an embedding.

        Args:
            text: Document text

        Returns:
            Normalized embedding vector
        """
        if not self._loaded:
            self.load()

        embedding = self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        return embedding

    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a query for searching (same as encode_single).

        This method exists for semantic clarity - queries and documents
        are encoded the same way with this model.

        Args:
            query: Search query

        Returns:
            Normalized embedding vector
        """
        return self.encode_single(query)

    def get_embedding_dimension(self) -> int:
        """Get the dimension of the output embeddings."""
        if not self._loaded:
            self.load()

        return self.model.get_sentence_embedding_dimension()

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._loaded
