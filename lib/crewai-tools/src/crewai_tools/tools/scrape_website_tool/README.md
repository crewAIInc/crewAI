# ScrapeWebsiteTool

## Description
A tool designed to extract and read the content of a specified website. It is capable of handling various types of web pages by making HTTP requests and parsing the received HTML content. This tool can be particularly useful for web scraping tasks, data collection, or extracting specific information from websites.

## Links and request headers

Set `include_links=True` on the tool to retain labeled HTTP(S) hyperlinks as inline Markdown. This is constructor configuration, not an agent input. The default, `False`, preserves the previous plain-text output exactly.

```python
tool = ScrapeWebsiteTool(
    website_url="https://example.com/docs/page",
    include_links=True,
)
```

For `<a href="/contact">Contact</a>`, the content changes from `Contact` to `[Contact](https://example.com/contact)`; the existing output prefix remains.

Relative links resolve against the final response URL after redirects, falling back to the requested URL when unavailable. HTML `<base>` elements are ignored. External HTTP(S) links are retained without fetching them. Missing or blank destinations, malformed URLs, raw whitespace/control characters, backslashes, angle brackets and double quotes in destinations are rejected. Non-web schemes (including `mailto:` and `tel:`) retain their readable text. Empty and image-only anchors do not receive invented labels. Markdown delimiters and ampersands are escaped to preserve their rendered meaning. This is link extraction, not full HTML-to-Markdown conversion or content sanitization; scraped content remains untrusted.

The default `User-Agent` is now `CrewAI-ScrapeWebsiteTool`, replacing the Chrome identifier, and no default `Referer` is sent. All other default headers are unchanged. A custom `headers` dictionary replaces the tool defaults without merging or changing key casing, so explicit User-Agent and Referer values remain usable. Passing `headers=None` or `headers={}` retains the existing request-library behavior. SSRF checks, redirect validation and the 15-second timeout are unchanged.

## Installation
Install the crewai_tools package
```shell
pip install 'crewai[tools]'
```

## Example
```python
from crewai_tools import ScrapeWebsiteTool

# To enable scrapping any website it finds during it's execution
tool = ScrapeWebsiteTool()

# Initialize the tool with the website URL, so the agent can only scrap the content of the specified website
tool = ScrapeWebsiteTool(website_url='https://www.example.com')
```

## Arguments
- `website_url` : Mandatory website URL to read the file. This is the primary input for the tool, specifying which website's content should be scraped and read.