"""``instructor`` ships with the litellm extra: the default install must work without it."""

import subprocess
import sys
import textwrap


def _run_without_instructor(code: str) -> subprocess.CompletedProcess[str]:
    """Run ``code`` in a fresh interpreter where ``import instructor`` fails."""
    prelude = "import sys; sys.modules['instructor'] = None\n"
    return subprocess.run(
        [sys.executable, "-c", prelude + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_converter_to_json_works_without_instructor():
    result = _run_without_instructor(
        """
        import asyncio
        from pydantic import BaseModel
        from crewai.utilities.converter import Converter

        class Answer(BaseModel):
            value: str

        class FunctionCallingLLM:
            def supports_function_calling(self):
                return True

            def call(self, messages, **kwargs):
                assert kwargs["response_model"] is Answer
                return Answer(value="ok")

            async def acall(self, messages, **kwargs):
                return self.call(messages, **kwargs)

        converter = Converter(
            llm=FunctionCallingLLM(),
            model=Answer,
            text="raw",
            instructions="convert",
            max_attempts=1,
        )
        print(converter.to_json())
        print(asyncio.run(converter.ato_json()))
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-2:] == ['{"value":"ok"}'] * 2
