import pytest
from click import ClickException

from crewai_cli.add_crew_to_flow import create_embedded_crew


@pytest.mark.parametrize(
    ("crew_name", "folder_name"),
    [
        ("data science!", "data_science"),
        ("v2.0", "v20"),
        ("sales/2026", "sales2026"),
        ("My Crew-2", "my_crew_2"),
    ],
)
def test_crew_names_become_importable_modules(tmp_path, crew_name, folder_name):
    crews = tmp_path / "flow" / "crews"
    crews.mkdir(parents=True)

    create_embedded_crew(crew_name, crews)

    generated = crews / folder_name / f"{folder_name}.py"
    assert generated.is_file()
    compile(generated.read_text(encoding="utf-8"), str(generated), "exec")


@pytest.mark.parametrize("crew_name", ["!!!", "123bad", "class", "  "])
def test_unusable_crew_names_are_rejected_before_writing(tmp_path, crew_name):
    crews = tmp_path / "crews"
    crews.mkdir()

    with pytest.raises(ClickException):
        create_embedded_crew(crew_name, crews)

    assert list(crews.iterdir()) == []
