# ReadAnyDoc Tools

## Description

`ReadAnyDocParseTool` and `ReadAnyDocExtractTool` wrap the open-source
[ReadAnyDoc](https://github.com/arpitpatel25/ReadAnyDoc) document parser (`Apache-2.0`)
for CrewAI agents:

- **`ReadAnyDocParseTool`**: Reads a local PDF, scan, photo, DOCX, XLSX, or PPTX and
  returns Markdown with tables preserved as Markdown tables, plus any warnings raised by
  the parser (such as unread pages or local text-layer fallbacks).
- **`ReadAnyDocExtractTool`**: Takes a `{field_name: description}` mapping and returns
  JSON containing extracted field values along with page and bounding-box citations so
  answers can be verified against the source document.

## Installation

`readanydoc` requires Python 3.12 or 3.13:

```shell
pip install 'crewai-tools[readanydoc]'
```

Or with `uv`:

```shell
uv add 'crewai-tools[readanydoc]'
```

## Environment Variables

| Variable | Required | Description |
| :-- | :-- | :-- |
| `ANTHROPIC_API_KEY` | No | Used for ReadAnyDoc vision passes. Without it, ReadAnyDoc falls back to local PDF text extraction and records a warning. |

## Parse Example

```python
from crewai_tools import ReadAnyDocParseTool

tool = ReadAnyDocParseTool()
markdown = tool.run(file_path="documents/invoice.pdf", pages=[1, 2])
print(markdown)
```

## Extract Example

```python
from crewai_tools import ReadAnyDocExtractTool

tool = ReadAnyDocExtractTool()
result = tool.run(
    file_path="documents/invoice.pdf",
    fields={
        "invoice_number": "Unique identifier printed on the invoice",
        "total_amount": "Final amount due including taxes",
    },
    instructions="Copy values exactly as printed on the invoice.",
)
print(result)
```

### Example Extraction Output

```json
{
  "data": {
    "invoice_number": "INV-2026-0042",
    "total_amount": "$1,250.00"
  },
  "citations": {
    "invoice_number": [
      {
        "content": "INV-2026-0042",
        "bbox": {
          "left": 0.72,
          "top": 0.14,
          "width": 0.16,
          "height": 0.03,
          "page": 1
        }
      }
    ]
  }
}
```

## Arguments

### `ReadAnyDocParseTool`

- `file_path`: Path to the local document (validated against `base_dir`, which defaults
  to the current working directory).
- `pages`: Optional list of 1-indexed page numbers to parse (`None` parses all pages).

### `ReadAnyDocExtractTool`

- `file_path`: Path to the local document (validated against `base_dir`).
- `fields`: Dictionary mapping each field name to a description of what it means.
- `instructions`: Optional system instructions guiding extraction.

### Constructor Options (Both Tools)

- `model`: Optional ReadAnyDoc reader model name (uses ReadAnyDoc default when `None`).
- `mode`: Pipeline mode, either `"engine"` (default) or `"model-only"`.
- `base_dir`: Allowed root directory for local file paths (defaults to cwd).
