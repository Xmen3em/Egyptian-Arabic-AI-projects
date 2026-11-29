"""Resolve an immutable Qwen revision and hash model/tokenizer metadata."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import RemoteEntryNotFoundError

from evaluation.environment import load_model_candidate


REQUIRED_FILES = ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json")


def _download_bytes(repo_id: str, filename: str, revision: str, *, repo_type="model", local_files_only=False) -> dict:
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        repo_type=repo_type,
        local_files_only=local_files_only,
    )
    content = Path(path).read_bytes()
    return {"content": content}


def resolve_model_manifest(model_id: str, revision: str = "main") -> dict:
    info = HfApi().model_info(model_id, revision=revision, files_metadata=False)
    if not info.sha or len(info.sha) != 40:
        raise ValueError(f"Hub did not resolve a full commit SHA for {model_id}")
    files = {}
    for filename in REQUIRED_FILES:
        try:
            raw = _download_bytes(model_id, filename, info.sha)["content"]
        except (FileNotFoundError, RemoteEntryNotFoundError) as error:
            raise FileNotFoundError(f"required model metadata missing: {filename}") from error
        files[filename] = hashlib.sha256(raw).hexdigest()
    try:
        raw_template = _download_bytes(model_id, "chat_template.jinja", info.sha)["content"]
    except (FileNotFoundError, RemoteEntryNotFoundError):
        raw_template = None
    if raw_template is not None:
        files["chat_template.jinja"] = hashlib.sha256(raw_template).hexdigest()
    return {
        "model_id": model_id,
        "requested_revision": revision,
        "revision": info.sha,
        "trust_remote_code": False,
        "file_sha256": files,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("configs/model-manifest.json"))
    args = parser.parse_args()
    candidate = load_model_candidate(args.config)
    manifest = resolve_model_manifest(candidate["model_id"], candidate.get("revision", "main"))
    manifest.update({key: value for key, value in candidate.items() if key not in {"model_id", "revision"}})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"model revision: {manifest['revision']}")
    print(f"manifest written: {args.output}")


if __name__ == "__main__":
    main()
