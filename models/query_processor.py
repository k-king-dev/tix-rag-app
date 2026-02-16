"""Query Processor using TinyBERT for encoding user queries."""

import torch
import numpy as np
from typing import Optional
from transformers import AutoTokenizer, AutoModel

from config import QUERY_MODEL


class QueryProcessor:
    """
    Processes user queries using TinyBERT.

    Model: prajjwal1/bert-tiny (4.4MB)
    - Tiny BERT variant for fast inference
    - Encodes queries into embeddings for similarity search
    """

    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the Query Processor.

        Args:
            model_name: HuggingFace model name (defaults to config setting)
        """
        self.model_name = model_name or QUERY_MODEL
        self.tokenizer = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._loaded = False

    def load(self) -> None:
        """Load the model and tokenizer."""
        if self._loaded:
            return

        print(f"Loading Query Processor model: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        self._loaded = True
        print("Query Processor loaded successfully")

    def encode(self, query: str) -> np.ndarray:
        """
        Encode a query into an embedding vector.

        Args:
            query: User's search query

        Returns:
            Normalized embedding vector
        """
        if not self._loaded:
            self.load()

        # Tokenize the query
        inputs = self.tokenizer(
            query,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=512
        )

        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Get embeddings
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Use mean pooling over the last hidden state
            embeddings = outputs.last_hidden_state.mean(dim=1)

        # Normalize the embedding
        embedding = embeddings.cpu().numpy()[0]
        embedding = embedding / np.linalg.norm(embedding)

        return embedding

    def get_embedding_dimension(self) -> int:
        """Get the dimension of the output embeddings."""
        if not self._loaded:
            self.load()

        return self.model.config.hidden_size

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._loaded
