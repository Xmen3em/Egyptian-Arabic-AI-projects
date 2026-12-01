"""Privacy-conscious environment capture and model candidate validation."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

import yaml

from egy_ticket_serving.config import get_settings


PACKAGES = ("torch", "transformers", "huggingface_hub", "safetensors", "accelerate")


def collect_environment(runtime_path: Path | None = None, prompts_path: Path | None = None) -> dict:
    import torch
    execution = {}
    if runtime_path is not None:
        runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
        torch.set_num_threads(runtime["torch_num_threads"])
        execution = {"attn_implementation": runtime["attn_implementation"], "torch_num_threads": torch.get_num_threads()}
    if prompts_path is not None:
        prompts = yaml.safe_load(prompts_path.read_text(encoding="utf-8"))
        if execution and (execution["attn_implementation"], execution["torch_num_threads"]) != (prompts["attn_implementation"], prompts["torch_num_threads"]):
            raise ValueError("runtime and prompt execution environments differ")

    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    cuda_available = False
    torch_version = packages["torch"]
    if torch_version:
        import torch

        cuda_available = bool(torch.cuda.is_available())
    memory_gb = None
    if platform.system() == "Windows":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong), ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong), ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            memory_gb = round(status.total_physical / (1024**3), 2)
    return {
        "python": platform.python_version(),
        **execution,
        "os": platform.platform(),
        "cpu": platform.processor() or "unknown",
        "architecture": platform.machine(),
        "ram_gb": memory_gb,
        "packages": packages,
        "device": "cpu",
        "dtype": "float32",
        "cuda_available": cuda_available,
        "gpu_name": None,
    }


def load_model_candidate(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    pinned = get_settings().model
    expected = {
        "model_id": pinned.model_id,
        "dtype": pinned.dtype,
        "device": pinned.device,
        "do_sample": False,
        "eos_token_id": list(pinned.eos_token_ids),
    }
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(f"model candidate requires {field}={value!r}")
    for field in ("max_input_characters", "max_new_tokens"):
        if not isinstance(config.get(field), int) or config[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runtime-config", type=Path)
    parser.add_argument("--prompt-config", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(collect_environment(args.runtime_config, args.prompt_config), indent=2) + "\n", encoding="utf-8")
    print(f"environment written: {args.output}")


if __name__ == "__main__":
    main()
