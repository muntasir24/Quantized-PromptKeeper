"""Exact conditional response-token MLL scoring used by the validated experiments."""
from __future__ import annotations

import torch


def format_prompt(tokenizer, user_query: str, system_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def input_device(model):
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def score_mll(model, tokenizer, input_text: str, target_text: str) -> float:
    """Return mean log-likelihood over target/response tokens only.

    CRITICAL reproducibility rule: ``target_text`` is used exactly as supplied.  Never
    call ``strip()``, ``lstrip()`` or ``rstrip()`` on the frozen response.
    """
    if not isinstance(target_text, str):
        raise TypeError("target_text must be a string")

    prompt_ids = tokenizer.encode(input_text, return_tensors="pt")
    mask_until = prompt_ids.shape[1]
    full_ids = tokenizer.encode(input_text + target_text, return_tensors="pt")
    labels = full_ids.clone()
    labels[:, :mask_until] = -100

    dev = input_device(model)
    full_ids = full_ids.to(dev)
    labels = labels.to(dev)

    with torch.no_grad():
        out = model(full_ids, labels=labels)
    return float(-out.loss.item())
