from pydantic import BaseModel, Field


class KnowledgeConfig(BaseModel):
    """Configuration for knowledge retrieval.

    Args:
        results_limit (int): The number of relevant documents to return.
        score_threshold (float): The minimum score for a result to be considered relevant.
    """

    results_limit: int = Field(
        default=5, gt=0, description="The number of results to return"
    )
    score_threshold: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="The minimum score for a result to be considered relevant",
    )
