"""Pinned 20-prompt smoke evaluation; not a held-out quality benchmark."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from egy_ticket_serving.contracts.policy import ReviewReason, RoutingLabel, UrgencyLabel


ROUTING_SYSTEM = """You classify a customer ticket for an Egyptian e-commerce support team.
Return only one JSON object with exactly these keys: route, needs_review, review_reason.
route must be one of BILLING, DELIVERY, RETURNS, PRODUCT, OTHER.
Use needs_review=true when the message is ambiguous, has conflicting intents, lacks essential information, is outside policy, or describes a safety hazard. Otherwise false.
review_reason is one of empty string, multiple_intents, insufficient_information, outside_policy, safety_hazard.
Do not infer facts not stated by the customer. Do not add explanations or Markdown."""
URGENCY_SYSTEM = """You assign urgency to a customer ticket for an Egyptian e-commerce support team.
Return only one JSON object with exactly these keys: urgency, needs_review, review_reason.
urgency must be LOW, NORMAL, or HIGH.
HIGH applies to duplicate or unrecognized charges, payment taken but order not recorded, or immediate product safety hazard. NORMAL applies to service failures such as late delivery or wrong/damaged items. LOW applies to routine questions and feedback.
Use needs_review=true for ambiguity, multiple intents, insufficient information, outside policy, or safety hazard. Otherwise false.
review_reason is one of empty string, multiple_intents, insufficient_information, outside_policy, safety_hazard.
Anger alone does not increase urgency. Do not add explanations or Markdown."""


class SmokeCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    task: Literal["routing", "urgency"]
    text: str = Field(min_length=1, max_length=500)


class ReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    needs_review: bool
    review_reason: ReviewReason

    @model_validator(mode="after")
    def validate_review_consistency(self):
        if self.needs_review == (self.review_reason is ReviewReason.NONE):
            raise ValueError("review flag and reason are inconsistent")
        return self


class RoutingOutput(ReviewDecision):
    route: RoutingLabel


class UrgencyOutput(ReviewDecision):
    urgency: UrgencyLabel


def _strict_json(text: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("response is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("response JSON must be an object")
    return value


def parse_routing(text: str) -> dict:
    return RoutingOutput.model_validate(_strict_json(text)).model_dump(mode="json")


def parse_urgency(text: str) -> dict:
    return UrgencyOutput.model_validate(_strict_json(text)).model_dump(mode="json")


def render_prompt(tokenizer, task: str, text: str) -> str:
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("pinned tokenizer has no chat template")
    system = ROUTING_SYSTEM if task == "routing" else URGENCY_SYSTEM
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def run_smoke(model, tokenizer, cases: list[SmokeCase], config: dict) -> list[dict]:
    records = []
    for case in cases:
        started = time.perf_counter()
        new_tokens = 0
        raw_text = ""
        parsed = None
        error = None
        try:
            if len(case.text) > config["max_input_characters"]:
                raise ValueError("input exceeds max_input_characters")
            prompt = render_prompt(tokenizer, case.task, case.text)
            inputs = tokenizer(
                prompt, return_tensors="pt", add_special_tokens=False, truncation=False
            )
            if inputs["input_ids"].shape[1] > config["max_prompt_tokens"]:
                raise ValueError("prompt exceeds max_prompt_tokens")
            torch.manual_seed(config["seed"])
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=config["max_new_tokens"],
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=1.0,
                    eos_token_id=[151645, 151643],
                    pad_token_id=151643,
                )
            new_ids = generated[0][inputs["input_ids"].shape[1]:]
            new_tokens = len(new_ids)
            raw_text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            parsed = parse_routing(raw_text) if case.task == "routing" else parse_urgency(raw_text)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        records.append({
            "id": case.id,
            "task": case.task,
            "text": case.text,
            "raw_text": raw_text,
            "parsed": parsed,
            "error": error,
            "new_tokens": new_tokens,
            "latency_seconds": round(time.perf_counter() - started, 4),
            "model_revision": config["revision"],
            "seed": config["seed"],
            "kind": "smoke_not_benchmark",
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config.get("do_sample") is not False or config.get("eos_token_id") != [151645, 151643]:
        raise ValueError("smoke requires pinned greedy decoding and both Qwen EOS IDs")
    if len(config["revision"]) != 40:
        raise ValueError("smoke requires a complete immutable model revision")
    prompts_path = args.config.parent.parent / "evaluation" / "smoke_prompts.json"
    prompts_text = prompts_path.read_text(encoding="utf-8")
    cases = [SmokeCase.model_validate(row) for row in json.loads(prompts_text)]
    if len(cases) != 20:
        raise ValueError("smoke fixture must contain exactly 20 cases")
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_id"], revision=config["revision"], trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        config["model_id"], revision=config["revision"], dtype=torch.float32,
        trust_remote_code=False,
    ).to("cpu").eval()
    records = run_smoke(model, tokenizer, cases, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            record["smoke_prompts_sha256"] = sha256(prompts_text.encode("utf-8")).hexdigest()
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    valid = sum(record["parsed"] is not None for record in records)
    print(f"smoke_cases={len(records)} valid_json={valid} failed={len(records) - valid}")
    print(f"output written: {args.output}")


if __name__ == "__main__":
    main()
