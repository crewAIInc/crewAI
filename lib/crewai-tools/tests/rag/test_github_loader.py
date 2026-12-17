from types import SimpleNamespace
from unittest.mock import patch

from crewai_tools.rag.loaders.github_loader import (
    GithubLoader,
    _MAX_ISSUE_LISTING_ITEMS,
)
from crewai_tools.rag.source_content import SourceContent
import pytest


@pytest.mark.parametrize("content_types", [["repo"], ["code"], ["repo", "code"]])
def test_github_loader_preserves_repository_source(content_types: list[str]) -> None:
    url = "https://github.com/example/project"
    repository = SimpleNamespace(
        full_name="example/project",
        description="An offline repository",
        language="Python",
        stargazers_count=1,
        forks_count=0,
        get_readme=lambda: SimpleNamespace(decoded_content=b"Repository README"),
        get_contents=lambda path: [],
    )
    with patch("crewai_tools.rag.loaders.github_loader.Github") as github:
        github.return_value.get_repo.return_value = repository
        result = GithubLoader().load(
            SourceContent(url), metadata={"content_types": content_types}
        )

    assert result.content
    assert result.source == url
    assert result.source == result.metadata["source"]
    assert result.metadata["repo"] == "example/project"
    assert result.doc_id == GithubLoader.generate_doc_id(url, result.content)


def test_github_loader_filters_pull_requests_before_limiting_issues() -> None:
    url = "https://github.com/example/project"
    pull_requests = [
        SimpleNamespace(pull_request={"url": f"https://example.test/pr/{number}"})
        for number in range(10)
    ]
    issues = [
        SimpleNamespace(
            pull_request=None, number=number, title=f"Issue {number}", body="Body"
        )
        for number in range(42, 48)
    ]
    repository = SimpleNamespace(get_issues=lambda **_: pull_requests + issues)
    with patch("crewai_tools.rag.loaders.github_loader.Github") as github:
        github.return_value.get_repo.return_value = repository
        result = GithubLoader().load(
            SourceContent(url), metadata={"content_types": ["issue"]}
        )

    assert result.content.count("- Issue #") == 5
    assert "- Issue #42: Issue 42" in result.content
    assert "- Issue #46: Issue 46" in result.content
    assert "Issue #47" not in result.content


def test_github_loader_bounds_issue_listing_scan() -> None:
    url = "https://github.com/example/project"
    pull_requests = [
        SimpleNamespace(pull_request={"url": f"https://example.test/pr/{number}"})
        for number in range(_MAX_ISSUE_LISTING_ITEMS)
    ]
    hidden_issue = SimpleNamespace(
        pull_request=None, number=42, title="Issue 42", body="Body"
    )

    class CountingIssues:
        consumed = 0

        def __iter__(self):
            for item in pull_requests + [hidden_issue]:
                self.consumed += 1
                yield item

    issues = CountingIssues()
    repository = SimpleNamespace(
        full_name="example/project",
        description="An offline repository",
        language="Python",
        stargazers_count=1,
        forks_count=0,
        get_issues=lambda **_: issues,
    )
    with patch("crewai_tools.rag.loaders.github_loader.Github") as github:
        github.return_value.get_repo.return_value = repository
        result = GithubLoader().load(
            SourceContent(url), metadata={"content_types": ["repo", "issue"]}
        )

    assert issues.consumed == _MAX_ISSUE_LISTING_ITEMS
    assert "- Issue #42" not in result.content


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/example/project",
        "https://www.github.com/example/project",
        "https://github.com/example/project?tab=readme-ov-file",
        "https://github.com/example/project#readme",
        "https://GITHUB.COM/example/project",
    ],
)
def test_github_loader_accepts_routed_url_forms(url: str) -> None:
    """URL forms DataTypes routes here must resolve to owner/repo."""
    repository = SimpleNamespace(
        full_name="example/project",
        description="An offline repository",
        language="Python",
        stargazers_count=1,
        forks_count=0,
    )
    with patch("crewai_tools.rag.loaders.github_loader.Github") as github:
        github.return_value.get_repo.return_value = repository
        result = GithubLoader().load(
            SourceContent(url), metadata={"content_types": ["repo"]}
        )

    github.return_value.get_repo.assert_called_once_with("example/project")
    assert result.metadata["repo"] == "example/project"
