# XLSXSearchTool

## Description

This tool is used to perform a RAG (Retrieval-Augmented Generation) search within an XLSX file's content. It allows users to semantically search for queries in the content of a specified XLSX file. This feature is particularly useful for extracting information from large Excel workbooks where traditional search methods might be inefficient. All tools with "Search" in their name, including XLSXSearchTool, are RAG tools designed for searching different sources of data.

Supported formats: `.xlsx` and `.xlsm` (macros are never executed). Legacy `.xls` files are not supported.

## Installation

Install the crewai_tools package

```shell
pip install 'crewai[tools]'
```

## Example

```python
from crewai_tools import XLSXSearchTool

# Initialize the tool with a specific XLSX file. This setup allows the agent to only search the given XLSX file.
tool = XLSXSearchTool(xlsx='path/to/your/excelfile.xlsx')

# OR

# Initialize the tool without a specific XLSX file. Agent  will need to provide the XLSX path at runtime.
tool = XLSXSearchTool()
```

## Arguments

- `xlsx` : The path to the XLSX file you want to search. This is a mandatory argument if the tool was initialized without a specific XLSX file; otherwise, it is optional.

## Custom model and embeddings

By default, the tool uses OpenAI for both embeddings and summarization. To customize the model, you can use a config dictionary as follows:

```python
tool = XLSXSearchTool(
    config=dict(
        llm=dict(
            provider="ollama", # or google, openai, anthropic, llama2, ...
            config=dict(
                model="llama2",
                # temperature=0.5,
                # top_p=1,
                # stream=true,
            ),
        ),
        embedder=dict(
            provider="google",
            config=dict(
                model="models/embedding-001",
                task_type="retrieval_document",
                # title="Embeddings",
            ),
        ),
    )
)
```
