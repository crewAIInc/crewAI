from unittest.mock import patch

from crewai_tools.tools.arxiv_paper_tool.arxiv_paper_tool import ArxivPaperTool


class FakeResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self):
        return b'''<feed xmlns="http://www.w3.org/2005/Atom">
          <entry><id>http://arxiv.org/abs/hep-th/9901001</id><title>First</title>
          <link title="pdf" href="https://arxiv.org/pdf/hep-th/9901001"/></entry>
          <entry><id>http://arxiv.org/abs/astro-ph/9901001</id><title>Second</title>
          <link title="pdf" href="https://arxiv.org/pdf/astro-ph/9901001"/></entry>
        </feed>'''


def test_legacy_arxiv_ids_use_distinct_download_names(tmp_path):
    tool = ArxivPaperTool(download_pdfs=True, save_dir=str(tmp_path))
    with (
        patch("urllib.request.urlopen", return_value=FakeResponse()),
        patch.object(ArxivPaperTool, "download_pdf") as download,
        patch("time.sleep"),
    ):
        tool._run("example")

    paths = [call.args[1] for call in download.call_args_list]
    assert len(paths) == 2
    assert paths[0] != paths[1]
    assert {path.name for path in paths} == {
        "hep-th_9901001.pdf",
        "astro-ph_9901001.pdf",
    }
