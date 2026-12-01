"""Deterministic identity hashes exposed by ``/v1/versions``."""

from hashlib import sha256
import json

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.prompts import demonstration_block


def _sha256_json(value) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(text.encode("utf-8")).hexdigest()


def config_hash(runtime) -> str:
    """sha256 of the effective config: config.py settings plus the loaded runtime config."""
    return _sha256_json({
        "settings": get_settings().model_dump(mode="json"),
        "runtime": runtime.model_dump(mode="json") if runtime is not None else None,
    })


def few_shot_demonstrations_hash(worker) -> str:
    """sha256 of the exact demonstration ids and per-task text placed in the prompt.

    Zero-shot prompts use no demonstrations, so they hash the empty selection.
    """
    used = worker.demonstrations if worker.prompt_candidate == "few_shot" else ()
    return _sha256_json({
        "scenario_ids": [record.scenario_id for record in used],
        "text": {task: demonstration_block(used, task) for task in ("routing", "urgency")},
    })


def trie_identity(worker) -> dict | None:
    """Per task: sha256 of the allowed token-id sequences and the number of allowed outputs."""
    if not worker.constraints:
        return None
    return {
        task: {
            "sha256": _sha256_json(sorted(trie.token_sequences)),
            "allowed_outputs": len(trie.token_sequences),
        }
        for task, trie in sorted(worker.constraints.items())
    }


def tokenizer_identity(worker) -> dict:
    pinned = get_settings().model
    get_vocab = getattr(worker.tokenizer, "get_vocab", None)
    vocab_sha256 = _sha256_json(sorted(get_vocab().items())) if callable(get_vocab) else None
    manifest_files = (getattr(worker, "model_manifest", None) or {}).get("file_sha256", {})
    return {
        "name": pinned.model_id,
        "revision": pinned.revision,
        "vocab_sha256": vocab_sha256,
        "file_sha256": {name: digest for name, digest in sorted(manifest_files.items()) if name.startswith("tokenizer")} or None,
    }
