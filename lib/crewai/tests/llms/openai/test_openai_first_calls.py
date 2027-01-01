"""The first two calls of a process, made at the same time."""

import subprocess
import sys

import pytest


PROGRAM = """
import threading
import crewai.llms.providers.openai.completion
import openai

sync, later = openai.OpenAI(api_key="x"), openai.AsyncOpenAI(api_key="x")
together, failed = threading.Barrier(2), []

def first(use):
    together.wait()
    try:
        use()
    except BaseException as e:
        failed.append(repr(e))

threads = [threading.Thread(target=first, args=(use,)) for use in (FIRST, SECOND)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
raise SystemExit("; ".join(failed) or None)
"""


@pytest.mark.parametrize(
    "second", ["later.chat.completions.create", "later.responses.create"]
)
def test_a_structured_and_a_plain_first_call_do_not_block_each_other(second):
    program = PROGRAM.replace(
        "FIRST", "lambda: sync.beta.chat.completions.parse"
    ).replace("SECOND", f"lambda: {second}")

    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=60
    )

    assert done.returncode == 0, done.stderr
