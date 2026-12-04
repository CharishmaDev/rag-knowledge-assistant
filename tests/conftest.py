import os
from pathlib import Path

import pytest
from sentence_transformers import SentenceTransformer, models
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from backend.services.embeddings import Embedder


@pytest.fixture(scope="session")
def tokenizer():
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
                                    cls_token="[CLS]", sep_token="[SEP]")


@pytest.fixture
def sample_dir():
    return Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture
def offline_embedder(tokenizer):
    # Exercise the real SentenceTransformer encode path with its offline BoW module.
    # The separately marked test exercises MiniLM when the model is available.
    model = SentenceTransformer(modules=[models.BoW([
        "sqlite", "wal", "checkpoint", "database", "writer", "faiss", "cosine", "normalized",
        "distance", "indexflatip", "fastapi", "swagger", "docs", "422", "validation",
    ])], device="cpu")

    class OfflineEmbedder(Embedder):
        @property
        def model(self):
            return model

        @property
        def tokenizer(self):
            return tokenizer

        @property
        def max_sequence_length(self):
            return 256

    return OfflineEmbedder("offline-bow-test", "cpu", 8)


@pytest.fixture(scope="session")
def minilm():
    if not (name := os.getenv("TEST_MINILM")):
        pytest.skip("Set TEST_MINILM to a cached MiniLM model path or Hugging Face model ID.")
    return Embedder(name, "cpu", 8)
