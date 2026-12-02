"""Token attribution for the text path (Integrated Gradients via Captum).

Shows which input tokens pushed the predicted score level up or down.
This is an exploratory diagnostic, not proof of causal reasoning (spec §14.3).
"""

from __future__ import annotations

from typing import Any

import torch
from captum.attr import LayerIntegratedGradients


def explain_text_tokens(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    token_type_ids: torch.Tensor | None = None,
    tokenizer=None,
    target_class: int | None = None,
    n_steps: int = 16,
) -> dict[str, Any]:
    """Compute per-token Integrated Gradients attributions for a single example (B=1)."""
    model.eval()
    device = next(model.parameters()).device
    ids = input_ids.to(device)
    mask = attention_mask.to(device)
    ttype = token_type_ids.to(device) if token_type_ids is not None else None

    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask, token_type_ids=ttype)
        pred_class = int(torch.argmax(logits, dim=-1).item())
    target = pred_class if target_class is None else int(target_class)

    def _forward_fn(inp_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        return model(input_ids=inp_ids, attention_mask=attn_mask, token_type_ids=ttype)

    emb_layer = model.text_encoder.backbone.embeddings
    lig = LayerIntegratedGradients(_forward_fn, emb_layer)
    baseline_ids = torch.zeros_like(ids)
    attributions = lig.attribute(
        inputs=ids,
        baselines=baseline_ids,
        additional_forward_args=(mask,),
        target=target,
        n_steps=n_steps,
    )
    # Sum over embedding dim and normalize to [-1, 1] by max magnitude.
    token_scores = attributions.sum(dim=-1).squeeze(0).detach().cpu()
    max_abs = float(token_scores.abs().max().item()) or 1.0
    norm_scores = (token_scores / max_abs).tolist()

    id_list = ids.squeeze(0).detach().cpu().tolist()
    tokens = (
        tokenizer.convert_ids_to_tokens(id_list)
        if tokenizer is not None
        else [str(i) for i in id_list]
    )

    items = [
        {"token": tok, "score": round(float(sc), 4)}
        for tok, sc, m in zip(tokens, norm_scores, mask.squeeze(0).tolist())
        if int(m) == 1
    ]
    return {
        "predicted_level": pred_class,
        "target_level": target,
        "token_attributions": items,
    }
