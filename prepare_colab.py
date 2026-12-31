"""Build a private, single-upload Colab notebook from the current source files."""
import json
from pathlib import Path


def build():
    root = Path(__file__).resolve().parent
    name = "Face_Liveness_CelebA_Spoof.ipynb"
    notebook = json.loads((root / "src" / name).read_text())
    paths = sorted((root/"src").glob("*.py"))
    paths += [root / path for path in ("test_celeba_spoof.py", "test_colab_storage.py", "test_protocol.py",
                                       "test_data_quality.py", "test_pipeline.py")]
    modules = {p.relative_to(root).as_posix(): p.read_text() for p in paths}
    setup = """# @title Load the bundled Python modules into a temporary directory
from pathlib import Path
import os, sys, tempfile
if "project_folder" not in globals():
    project_folder = Path(tempfile.mkdtemp(prefix="celeba-project-"))
    sys.path.insert(0, str(project_folder))
os.chdir(project_folder)
for file, contents in SOURCE_FILES.items():
    path = project_folder / file
    path.parent.mkdir(exist_ok=True)
    path.write_text(contents, encoding="utf-8")
print("Project", project_folder)
"""
    setup = setup.replace("for file, contents in SOURCE_FILES.items():",
                          "source_files = " + json.dumps(modules, indent=1, ensure_ascii=False)
                          + "\nfor file, contents in source_files.items():")
    notebook["cells"][1]["source"] = setup.splitlines(keepends=True)
    output = root / "runs" / "celeba-switch" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n")
    print(output)


if __name__ == "__main__":
    build()
