"""Execute every project case-study notebook on the constructed fixture.

The committed notebooks carry outputs from the real Ames data, which is not
redistributed. CI cannot see that file, so it re-executes each notebook with
``DSM_CONFIG`` pointing at the fixture configuration. This proves the
notebooks restart and run top to bottom through the package API. The
committed real-data outputs are left unchanged.
"""

import os
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).parents[1]
PROJECT_NOTEBOOKS = sorted(
    path
    for path in (PROJECT_ROOT / "notebooks").glob("[0-9][0-9]-*.ipynb")
    if not path.name.startswith("00-")
)
REQUIRED_SECTIONS = (
    "Investigation contract",
    "Data provenance and fitness for purpose",
    "Purposeful exploration",
    "Experimental boundaries and baseline",
    "Mathematical model",
    "Student implementation and verification",
    "Results, uncertainty, and practical meaning",
    "Failure analysis",
    "Conclusion and production decision",
)


def test_project_notebooks_exist() -> None:
    assert PROJECT_NOTEBOOKS


@pytest.mark.parametrize("path", PROJECT_NOTEBOOKS, ids=lambda path: path.name)
def test_project_notebook_tells_the_complete_story(path: Path) -> None:
    notebook = nbformat.read(path, as_version=4)
    markdown = "\n".join(c.source for c in notebook.cells if c.cell_type == "markdown")
    code = "\n".join(c.source for c in notebook.cells if c.cell_type == "code")
    assert notebook.cells[0].source.startswith("# ")
    assert "STUDENT WORK" not in markdown
    assert "dsm_project" in code
    for section in REQUIRED_SECTIONS:
        assert section in markdown, section
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            assert cell.source.count("$$") % 2 == 0


@pytest.mark.parametrize("path", PROJECT_NOTEBOOKS, ids=lambda path: path.name)
def test_project_notebook_executes_on_the_fixture(path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DSM_CONFIG", "configs/ames_fixture.toml")
    monkeypatch.setenv("DSM_FAST", "1")
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(
        notebook,
        timeout=600,
        kernel_name="dsm-project",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
        env=dict(os.environ),
    ).execute()
