"""Pinned 20-prompt smoke evaluation; not a held-out quality benchmark."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.runtime import preflight_model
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
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def within_input_limit(cls, text: str) -> str:
        limit = get_settings().evaluation.max_input_characters
        if len(text) > limit:
            raise ValueError(f"text exceeds {limit} characters")
        return text


def generation_kwargs(max_new_tokens: int) -> dict:
    """Pinned greedy decoding arguments shared by every smoke generate call."""
    pinned = get_settings().model
    return {
        "max_new_tokens": max_new_tokens, "do_sample": False,
        "temperature": None, "top_p": None, "top_k": None, "repetition_penalty": 1.0,
        "eos_token_id": list(pinned.eos_token_ids), "pad_token_id": pinned.pad_token_id,
    }


preflight_smoke = preflight_model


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
                    from egy_ticket_serving.engine.constraints import PrefixConstraintProcessor
                    trie = CanonicalOutputTrie(tokenizer, case.task)
                    processors = [PrefixConstraintProcessor.from_attention_mask([trie], inputs["attention_mask"])]
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs, **generation_kwargs(config["max_new_tokens"]),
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
        config["max_new_tokens"] = get_settings().constrained_max_new_tokens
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
