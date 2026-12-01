"""Pinned 20-prompt smoke evaluation; not a held-out quality benchmark."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from egy_ticket_serving.contracts.policy import ReviewReason, RoutingLabel, UrgencyLabel
from egy_ticket_serving.prompts import (
    ROUTING_SYSTEM,
    URGENCY_SYSTEM,
    PARSER_VERSION,
    RoutingOutput,
    UrgencyOutput,
    parse_routing,
    parse_urgency,
    render_prompt,
)


class SmokeCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    task: Literal["routing", "urgency"]
    text: str = Field(min_length=1, max_length=500)


def preflight_smoke(config: dict, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_id") != config.get("model_id"):
        raise ValueError("model_id does not match pinned manifest")
    revision = config.get("revision")
    if manifest.get("revision") != revision or not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("revision does not match complete pinned manifest")
    for field in ("dtype", "device", "do_sample", "eos_token_id"):
        if manifest.get(field) != config.get(field):
            raise ValueError(f"{field} does not match pinned manifest")
    if manifest.get("trust_remote_code") is not False:
        raise ValueError("remote model code must remain disabled")
    required = {"config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"}
    if not required.issubset(manifest.get("file_sha256", {})):
        raise ValueError("manifest is missing required model/tokenizer hashes")
    if config.get("do_sample") is not False or config.get("eos_token_id") != [151645, 151643]:
        raise ValueError("smoke requires pinned greedy decoding and both Qwen EOS IDs")
    if config.get("dtype") != "float32" or config.get("device") != "cpu":
        raise ValueError("smoke requires FP32 CPU")
    return manifest


def run_smoke(model, tokenizer, cases: list[SmokeCase], config: dict, output_path: Path | None = None) -> list[dict]:
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("pinned tokenizer has no chat template")
    records = []
    output = output_path.open("w", encoding="utf-8", newline="\n") if output_path else None
    try:
        for case in cases:
            started = time.perf_counter()
            new_tokens = None
            raw_text = ""
            parsed = None
            error = None
            try:
                if len(case.text) > config["max_input_characters"]:
                    raise ValueError("input exceeds max_input_characters")
                prompt = render_prompt(tokenizer, case.task, case.text)
                inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False, truncation=False)
                if inputs["input_ids"].shape[1] > config["max_prompt_tokens"]:
                    raise ValueError("prompt exceeds max_prompt_tokens")
                torch.manual_seed(config["seed"])
                processors = None
                if config.get("constrained_decoding"):
                    from egy_ticket_serving.engine.constraints import CanonicalOutputTrie
                    processors = [CanonicalOutputTrie(tokenizer, case.task).processor(inputs["input_ids"].shape[1])]
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs, max_new_tokens=config["max_new_tokens"], do_sample=False,
                        temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                        eos_token_id=[151645, 151643], pad_token_id=151643,
                        logits_processor=processors,
                    )
                new_ids = generated[0][inputs["input_ids"].shape[1]:]
                new_tokens = len(new_ids)
                raw_text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                parsed = parse_routing(raw_text) if case.task == "routing" else parse_urgency(raw_text)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            record = {
                "id": case.id, "task": case.task, "text": case.text,
                "raw_text": raw_text, "parsed": parsed, "error": error,
                "new_tokens": new_tokens,
                "latency_seconds": round(time.perf_counter() - started, 4),
                "model_revision": config["revision"], "seed": config["seed"],
                "kind": "smoke_not_benchmark", "parser_version": "review-reason-v2",
                "constrained_decoding": config.get("constrained_decoding", False),
                "environment_sha256": config["environment_sha256"],
                "model_manifest_sha256": config["model_manifest_sha256"],
                "smoke_prompts_sha256": config["smoke_prompts_sha256"],
                "smoke_config_sha256": config["smoke_config_sha256"],
            }
            records.append(record)
            if output:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
    finally:
        if output:
            output.close()
    return records



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--constrained", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    prompt_runtime = yaml.safe_load((args.config.parent / "prompts-v1.yaml").read_text(encoding="utf-8"))
    torch.set_num_threads(prompt_runtime["torch_num_threads"])
    if args.constrained:
        config["constrained_decoding"] = True
        config["max_new_tokens"] = 24
    if config.get("do_sample") is not False or config.get("eos_token_id") != [151645, 151643]:
        raise ValueError("smoke requires pinned greedy decoding and both Qwen EOS IDs")
    manifest_path = args.config.parent / "model-manifest.json"
    manifest = preflight_smoke(config, manifest_path)
    config["model_manifest_sha256"] = sha256(manifest_path.read_bytes()).hexdigest()
    environment_path = args.config.parent.parent / "artifacts" / "public" / "environment.json"
    config["environment_sha256"] = sha256(environment_path.read_bytes()).hexdigest()
    config["smoke_config_sha256"] = sha256(args.config.read_bytes()).hexdigest()
    prompts_path = args.config.parent.parent / "evaluation" / "smoke_prompts.json"
    prompts_text = prompts_path.read_text(encoding="utf-8")
    cases = [SmokeCase.model_validate(row) for row in json.loads(prompts_text)]
    if len(cases) != 20:
        raise ValueError("smoke fixture must contain exactly 20 cases")
    config["smoke_prompts_sha256"] = sha256(prompts_text.encode("utf-8")).hexdigest()
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_id"], revision=config["revision"], trust_remote_code=False
    )
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("pinned tokenizer has no chat template")
    model = AutoModelForCausalLM.from_pretrained(
        config["model_id"], revision=config["revision"], dtype=torch.float32,
        trust_remote_code=False, attn_implementation=prompt_runtime["attn_implementation"],
    ).to("cpu").eval()
    records = run_smoke(model, tokenizer, cases, config, args.output)

    valid = sum(record["parsed"] is not None for record in records)
    print(f"smoke_cases={len(records)} valid_json={valid} failed={len(records) - valid}")
    print(f"output written: {args.output}")


if __name__ == "__main__":
    main()
