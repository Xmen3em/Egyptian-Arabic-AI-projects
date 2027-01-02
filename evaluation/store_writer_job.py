# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "huggingface_hub==2.5.0",
#   "xgrammar==0.2.9",
# ]
# ///
"""Let one language model write drafts for the store assistant. Runs as a Hugging Face Job; docs/commands.md has the command.

It reads finished prompts and prints each result as soon as it exists, so a job that is stopped loses only the reply it was
writing. `python -m evaluation.store_job_files read` takes the results out of the log. The job sees only this file and the
prompts, so it cannot import the project. It needs no token and saves nothing else.
"""

import argparse
from collections.abc import Callable, Iterable, Sequence
from hashlib import sha256
import json
from pathlib import Path
import time
from typing import NamedTuple

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


MARK = "STORE-JOB "


class Model(NamedTuple):
    revision: str
    end_tokens: tuple[int, ...]  # the end of a turn and the end of a text. A model can stop at either one.


MODELS = {
    # Its config names only the second token, but its chat template ends a turn with the first one.
    "Qwen/Qwen3.5-4B": Model("851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", (248046, 248044)),
    "Qwen/Qwen2.5-0.5B-Instruct": Model("7ae557604adf67be50417f59c2c2f167def9a775", (151645, 151643)),
}


def read_requests(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def marked(record: dict) -> str:
    """One line for the log. Only ASCII, so no log viewer can change the Arabic or break the line."""
    return MARK + json.dumps(record)


class Writer:
    """Writes one draft at a time, as the support agent would get it. Always the same words for the same prompt."""

    def __init__(self, model, tokenizer, end_tokens: Sequence[int]):
        self.model, self.tokenizer, self.end_tokens = model, tokenizer, list(end_tokens)
        # A model can come with its own settings, such as a penalty for repeated words. They are not used.
        self.model.generation_config = GenerationConfig(do_sample=False, eos_token_id=self.end_tokens, pad_token_id=self.end_tokens[-1])
        self._grammars = None

    def write(self, request: dict) -> dict:
        inputs = self.tokenizer.apply_chat_template(
            request["messages"], add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True,
        ).to(self.model.device)
        started = time.perf_counter()
        force = [self._force(request["schema"])] if request["schema"] else []
        forced = time.perf_counter()
        with torch.inference_mode():
            written = self.model.generate(**inputs, max_new_tokens=request["max_new_tokens"], logits_processor=force)
        prompt_tokens = inputs["input_ids"].shape[1]
        new = written[0, prompt_tokens:].tolist()  # waits for the GPU, so the time below is complete
        return {
            "raw": self.tokenizer.decode(new, skip_special_tokens=True), "cut_off": new[-1] not in self.end_tokens,
            "seconds": time.perf_counter() - started, "grammar_seconds": forced - started,
            "prompt_tokens": prompt_tokens, "new_tokens": len(new), "end_token": new[-1]}

    def _force(self, schema: dict):
        """Allow only tokens that fit the JSON schema. One is needed for each reply."""
        from xgrammar import GrammarCompiler, TokenizerInfo
        from xgrammar.contrib.hf import LogitsProcessor

        if self._grammars is None:
            size = self.model.get_output_embeddings().weight.shape[0]  # larger than the vocabulary of the tokenizer
            self._grammars = GrammarCompiler(
                TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=size, stop_token_ids=self.end_tokens))
        # Without this, a model may write spaces until it reaches its longest length.
        return LogitsProcessor(self._grammars.compile_json_schema(json.dumps(schema), any_whitespace=False))


def answer_all(
    requests: Iterable[dict], write: Callable[[dict], dict], report: Callable[[dict], None], seconds_left: Callable[[], float],
) -> None:
    """Report one result for each request, also when there is no text. One failure does not stop the others."""
    for request in requests:
        name = {key: request[key] for key in ("run", "ticket_id", "input_sha256", "messages_sha256")}
        if seconds_left() <= 0:
            report(name | {"error": "not started: the time of the job was over"})
            continue
        try:
            result = write(request)
        except Exception as error:  # written down for this ticket, and counted in the report
            result = {"error": f"{type(error).__name__}: {error}"}
        report(name | result)


def load(name: str, device: str) -> tuple[Writer, dict]:
    """The pinned model as a text model in bfloat16, and how long that took."""
    model, started = MODELS[name], time.perf_counter()
    source = {"pretrained_model_name_or_path": name, "revision": model.revision}
    tokenizer = AutoTokenizer.from_pretrained(**source)
    text_model, loading = AutoModelForCausalLM.from_pretrained(**source, dtype=torch.bfloat16, output_loading_info=True)
    if loading["missing_keys"]:  # these would be random numbers, and every reply would be nonsense
        raise SystemExit(f"weights are missing: {sorted(loading['missing_keys'])[:5]}")
    text_model = text_model.to(device).eval()
    return Writer(text_model, tokenizer, model.end_tokens), {
        "load_seconds": time.perf_counter() - started, "class": type(text_model).__name__, "dtype": str(text_model.dtype),
        "parameters": text_model.num_parameters()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--requests", required=True, type=Path, help="The file of `evaluation.store_job_files prepare`.")
    parser.add_argument("--minutes", required=True, type=float, help="No new reply starts after this time.")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="cpu is only for a free trial of a small model.")
    args = parser.parse_args()
    started = time.perf_counter()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("torch cannot see a GPU, so this job would only waste money")
    transformers.utils.logging.disable_progress_bar()
    requests = read_requests(args.requests)

    def report(record: dict) -> None:
        print(marked(record), flush=True)

    writer, loaded = load(args.model, args.device)
    gpu = args.device == "cuda"
    report({
        "kind": "start", "model": args.model, "revision": MODELS[args.model].revision, "end_tokens": MODELS[args.model].end_tokens,
        "thinking": False, "sampling": "greedy", "replies_at_once": 1, **loaded, "requests": len(requests),
        "sha256": {"script": sha256(Path(__file__).read_bytes()).hexdigest(), "requests": sha256(args.requests.read_bytes()).hexdigest()},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "device": torch.cuda.get_device_name() if gpu else "cpu",
        "model_memory_gb": torch.cuda.memory_allocated() / 1e9 if gpu else None})
    answer_all(
        requests, writer.write, lambda row: report({"kind": "reply"} | row),
        lambda: args.minutes * 60 - (time.perf_counter() - started))
    report({
        "kind": "end", "seconds": time.perf_counter() - started,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if gpu else None,
        "reserved_memory_gb": torch.cuda.max_memory_reserved() / 1e9 if gpu else None})


if __name__ == "__main__":
    main()
