import hashlib
from typing import Any


def compute_sha256(content: str) -> str:
    """Compute the SHA-256 hash of the given content.

    Args:
      content: The content to hash.

    Returns:
      The SHA-256 hash of the content as a hexadecimal string.
    """
    return hashlib.sha256(content.encode()).hexdigest()


def sanitize_metadata_for_chromadb(metadata: dict[str, Any]) -> dict[str, Any]:
    """Sanitize metadata to ensure ChromaDB compatibility.

    ChromaDB only accepts str, int, float, or bool values in metadata.
    This function converts other types to strings and drops ``None`` values,
    which ChromaDB rejects.

    Args:
        metadata: Dictionary of metadata to sanitize

    Returns:
        Sanitized metadata dictionary with only ChromaDB-compatible values
    """
    sanitized = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
        elif isinstance(value, (list, tuple)):
            # None entries are dropped like top-level None values instead
            # of being joined in as the literal text "None"; a list left
            # empty by that (or empty to begin with) drops the key rather
            # than storing an empty string.
            items = [str(v) for v in value if v is not None]
            if items:
                sanitized[key] = " | ".join(items)
        else:
            sanitized[key] = str(value)
    return sanitized
