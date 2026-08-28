from __future__ import annotations

import os
from typing import Iterable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .gpu import clear_gpu, sync_gpus


def resolve_hf_token() -> str | None:
    """Read a token without ever printing it."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient
        secrets = UserSecretsClient()
        try:
            value = secrets.get_secret("HF_TOKEN")
        except Exception:
            value = None
        if value:
            return value
    except Exception:
        pass
    return None


def bnb_config(method: str) -> BitsAndBytesConfig:
    if method == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    if method == "int4_nf4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    if method == "int4_nf4_nodq":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=False,
            bnb_4bit_compute_dtype=torch.float16,
        )
    if method == "int4_fp4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="fp4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    raise ValueError(f"Unknown BitsAndBytes method: {method}")


def _max_memory(max_memory_gib: float | None) -> dict | None:
    if max_memory_gib is None or not torch.cuda.is_available():
        return None
    return {i: f"{max_memory_gib:g}GiB" for i in range(torch.cuda.device_count())}


def load_tokenizer(model_id: str, token: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
    if tokenizer.chat_template is None:
        raise RuntimeError(f"Tokenizer for {model_id} has no chat template")
    return tokenizer


def load_fp16_model(
    model_id: str,
    token: str | None = None,
    device_map: str = "balanced",
    max_memory_gib: float | None = 13.0,
):
    clear_gpu()
    kwargs = {
        "device_map": device_map,
        "dtype": torch.float16,
        "low_cpu_mem_usage": True,
        "token": token,
    }
    mm = _max_memory(max_memory_gib)
    if mm:
        kwargs["max_memory"] = mm
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
    sync_gpus()
    return model


def load_bnb_model(
    model_id: str,
    method: str,
    token: str | None = None,
    device_map: str = "balanced",
    max_memory_gib: float | None = 13.0,
):
    clear_gpu()
    kwargs = {
        "device_map": device_map,
        "low_cpu_mem_usage": True,
        "token": token,
        "quantization_config": bnb_config(method),
    }
    mm = _max_memory(max_memory_gib)
    if mm:
        kwargs["max_memory"] = mm
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
    sync_gpus()
    return model
