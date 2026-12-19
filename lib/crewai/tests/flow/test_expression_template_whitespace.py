import pytest

from crewai.flow.expressions import Expression


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        ("${state.count}", 42),
        ("  ${state.count}  ", "  42  "),
        ("${state.count}\n", "42\n"),
        (" ${state.name} ", " Alice "),
        ("count: ${state.count}", "count: 42"),
    ],
)
def test_template_preserves_literal_whitespace(template, expected):
    context = {"state": {"count": 42, "name": "Alice"}}

    assert Expression(template, context=context).render_template() == expected
