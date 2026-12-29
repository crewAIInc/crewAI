"""Type definitions for the embeddings module."""

import json
import logging
from typing import Annotated, Any, Final, Literal, TypeAlias

from pydantic import BeforeValidator, PlainSerializer, ValidationInfo

from crewai.rag.core.base_embeddings_provider import BaseEmbeddingsProvider
from crewai.rag.embeddings.providers.assetfeed.types import AssetFeedProviderSpec
from crewai.rag.embeddings.providers.aws.types import BedrockProviderSpec
from crewai.rag.embeddings.providers.cohere.types import CohereProviderSpec
from crewai.rag.embeddings.providers.custom.types import CustomProviderSpec
from crewai.rag.embeddings.providers.google.types import (
    GenerativeAiProviderSpec,
    VertexAIProviderSpec,
)
from crewai.rag.embeddings.providers.huggingface.types import HuggingFaceProviderSpec
from crewai.rag.embeddings.providers.ibm.types import (
    WatsonXProviderSpec,
)
from crewai.rag.embeddings.providers.instructor.types import InstructorProviderSpec
from crewai.rag.embeddings.providers.jina.types import JinaProviderSpec
from crewai.rag.embeddings.providers.microsoft.types import AzureProviderSpec
from crewai.rag.embeddings.providers.ollama.types import OllamaProviderSpec
from crewai.rag.embeddings.providers.onnx.types import ONNXProviderSpec
from crewai.rag.embeddings.providers.openai.types import OpenAIProviderSpec
from crewai.rag.embeddings.providers.openclip.types import OpenCLIPProviderSpec
from crewai.rag.embeddings.providers.openrouter.types import OpenRouterProviderSpec
from crewai.rag.embeddings.providers.oracle.types import OracleProviderSpec
from crewai.rag.embeddings.providers.roboflow.types import RoboflowProviderSpec
from crewai.rag.embeddings.providers.sentence_transformer.types import (
    SentenceTransformerProviderSpec,
)
from crewai.rag.embeddings.providers.text2vec.types import Text2VecProviderSpec
from crewai.rag.embeddings.providers.voyageai.types import VoyageAIProviderSpec
from crewai.utilities.saved_credentials import (
    RESTORE_HINT,
    in_checkpoint,
    restore_credentials,
    save_credentials,
)


logger = logging.getLogger(__name__)

ProviderSpec: TypeAlias = (
    AssetFeedProviderSpec
    | AzureProviderSpec
    | BedrockProviderSpec
    | CohereProviderSpec
    | CustomProviderSpec
    | GenerativeAiProviderSpec
    | HuggingFaceProviderSpec
    | InstructorProviderSpec
    | JinaProviderSpec
    | OllamaProviderSpec
    | ONNXProviderSpec
    | OpenAIProviderSpec
    | OpenCLIPProviderSpec
    | OpenRouterProviderSpec
    | OracleProviderSpec
    | RoboflowProviderSpec
    | SentenceTransformerProviderSpec
    | Text2VecProviderSpec
    | VertexAIProviderSpec
    | VoyageAIProviderSpec
    | WatsonXProviderSpec
)

AllowedEmbeddingProviders = Literal[
    "assetfeed",
    "azure",
    "amazon-bedrock",
    "cohere",
    "custom",
    "google-generativeai",
    "google-vertex",
    "huggingface",
    "instructor",
    "jina",
    "ollama",
    "onnx",
    "openai",
    "openclip",
    "openrouter",
    "oracle",
    "roboflow",
    "sentence-transformer",
    "text2vec",
    "voyageai",
    "watsonx",
]

EmbedderConfig: TypeAlias = (
    ProviderSpec | BaseEmbeddingsProvider[Any] | type[BaseEmbeddingsProvider[Any]]
)

# Settings that hold a credential, in any provider's config.
_CREDENTIALS: Final = frozenset(
    {
        "api_key",
        "connection_params",
        "credentials",
        "default_headers",
        "password",
        "projects_token",
        "session",
        "token",
    }
)


def _is_data(value: Any) -> bool:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


def without_credentials(spec: dict[str, Any]) -> dict[str, Any]:
    """An embedder's settings as they are saved.

    A checkpoint is read back to resume a run, so it keeps the credentials that are
    data, each as a reference to the variable that holds it if one does. Any other
    dump is without credentials at any depth.
    """
    kept = in_checkpoint()
    saved: dict[str, Any] = {}
    for key, value in spec.items():
        if key in _CREDENTIALS:
            if kept and _is_data(value):
                saved[key] = save_credentials(value, credential=True)
        else:
            saved[key] = (
                without_credentials(value) if isinstance(value, dict) else value
            )
    return saved


def _with_credentials(spec: dict[str, Any], missing: list[str]) -> dict[str, Any]:
    restored: dict[str, Any] = {}
    for key, value in spec.items():
        if key in _CREDENTIALS and value is not None:
            value = restore_credentials(value, missing, key)
            if value is None:
                continue
        elif isinstance(value, dict):
            value = _with_credentials(value, missing)
        restored[key] = value
    return restored


def restore_embedder(value: Any, info: ValidationInfo) -> Any:
    """Read an embedder's credentials back when a checkpoint is restored."""
    if not isinstance(value, dict) or not (info.context or {}).get("from_checkpoint"):
        return value
    missing: list[str] = []
    restored = _with_credentials(value, missing)
    if missing:
        logger.warning(
            "An embedder was restored without %s. %s.",
            ", ".join(sorted(set(missing))),
            RESTORE_HINT,
        )
    return restored


def _serialize_embedder(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, dict) and value.get("provider") != "custom":
        return without_credentials(value)
    logger.warning(
        "An embedder that is a class, an instance or a custom callable cannot be "
        "saved in a checkpoint; set it again after restoring."
    )
    return None


SavedEmbedderConfig: TypeAlias = Annotated[
    EmbedderConfig | None,
    BeforeValidator(restore_embedder),
    PlainSerializer(_serialize_embedder, return_type=dict | None, when_used="json"),
]
