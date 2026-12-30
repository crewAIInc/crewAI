# QdrantVectorSearchTool

## Description

This tool is specifically crafted for conducting semantic searches within docs within a Qdrant vector database. Use this tool to find semantically similar docs to a given query.

Qdrant is a vector database that is used to store and query vector embeddings. You can follow their docs here: https://qdrant.tech/documentation/

## Installation

Install the crewai_tools package by executing the following command in your terminal:

```shell
uv pip install 'crewai[tools] qdrant-client openai'
```

## Example

To utilize the QdrantVectorSearchTool for different use cases, follow these examples: Default model is openai.

```python
from crewai import Agent
from crewai_tools import QdrantVectorSearchTool
from crewai_tools.tools.qdrant_vector_search_tool.qdrant_search_tool import (
    QdrantConfig,
)

# Connection and search settings go in QdrantConfig
tool = QdrantVectorSearchTool(
    qdrant_config=QdrantConfig(
        qdrant_url="https://your-qdrant-cluster-url.com",
        qdrant_api_key="your-qdrant-api-key",  # (optional)
        collection_name="example_collections",
        limit=3,
    )
)


# Adding the tool to an agent
rag_agent = Agent(
    role="RAG assistant",
    goal="Answer questions with the help of the QdrantVectorSearchTool",
    backstory="You retrieve the most relevant docs from the Qdrant database before answering.",
    llm="gpt-4o-mini",
    tools=[tool],
)
```

## Arguments

- `qdrant_config` : A `QdrantConfig` with the connection and search settings. (Required)
  - `qdrant_url` : The URL of the Qdrant cluster. (Required)
  - `collection_name` : The name of the collection to search within. (Required)
  - `qdrant_api_key` : The API key for the Qdrant cluster. (Optional)
  - `limit` : The number of results to return. Defaults to 3. (Optional)
  - `score_threshold` : The minimum similarity score of a result. Defaults to 0.35. (Optional)
  - `filter` : A Qdrant `Filter` applied to every search. (Optional)
- `custom_embedding_fn` : A function, or its import path as a string (e.g. `"my_package.embeddings.embed"`), that turns the query into a vector, if you don't want the default OpenAI embeddings. (Optional)

