from importlib.metadata import version
import subprocess
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_is_valid_toml():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["project"]["name"] == "egy-ticket-serving"


def test_project_metadata_and_public_scope():
    assert version("egy-ticket-serving") == "0.1.0"
    assert (ROOT / "LICENSE").is_file()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for expected in ("P0", "Qwen2.5-0.5B-Instruct", "single-reviewer"):
        assert expected in readme


def test_no_credentials_or_model_cache_files_are_present():
    forbidden_names = {".env", "credentials.json"}
    forbidden_parts = {".venv", "model_cache", "models--Qwen--Qwen2.5-0.5B-Instruct"}
    tracked = subprocess.check_output(
        ["git", "ls-files"], cwd=ROOT, text=True
    ).splitlines()
    for filename in tracked:
        path = ROOT / filename
        assert path.name not in forbidden_names
        assert not forbidden_parts.intersection(path.parts)
