from typing import Any

from pydantic import BaseModel


def process_config(
    values: dict[str, Any], model_class: type[BaseModel]
) -> dict[str, Any]:
    """Process the config dictionary and update the values accordingly.

    Args:
        values: The dictionary of values to update.
        model_class: The Pydantic model class to reference for field validation.

    Returns:
        The updated values dictionary.
    """
    config = values.get("config", {})
    if not config:
        return values

    for key, value in config.items():
        if key not in model_class.model_fields:
            continue

        existing = values.get(key)
        if isinstance(value, dict) and isinstance(existing, dict):
            # Merge nested config under explicitly provided keys: explicit
            # values win, config supplies the keys they leave unset.
            values[key] = {**value, **existing}
        elif existing is None:
            values[key] = value

    values.pop("config", None)
    return values
