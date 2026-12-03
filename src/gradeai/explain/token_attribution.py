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
    ref_input_ids: torch.Tensor | None = None,
    ref_attention_mask: torch.Tensor | None = None,
    ref_token_type_ids: torch.Tensor | None = None,
    images: torch.Tensor | None = None,
    has_image: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute per-token Integrated Gradients attributions for a single example (B=1)."""
    model.eval()
    device = next(model.parameters()).device
    ids = input_ids.to(device)
    mask = attention_mask.to(device)
    ttype = token_type_ids.to(device) if token_type_ids is not None else None
    r_ids = ref_input_ids.to(device) if ref_input_ids is not None else None
    r_mask = ref_attention_mask.to(device) if ref_attention_mask is not None else None
    r_ttype = ref_token_type_ids.to(device) if ref_token_type_ids is not None else None
    imgs = images.to(device) if images is not None else None
    has_img = has_image.to(device) if has_image is not None else None

    with torch.no_grad():
        logits = model(
            input_ids=ids,
            attention_mask=mask,
            token_type_ids=ttype,
            ref_input_ids=r_ids,
            ref_attention_mask=r_mask,
            ref_token_type_ids=r_ttype,
            images=imgs,
            has_image=has_img,
        )
        pred_class = int(torch.argmax(logits, dim=-1).item())
    target = pred_class if target_class is None else int(target_class)

    is_siamese = getattr(model.text_encoder, "encoding_mode", "cross_encoder") == "siamese"
    if is_siamese:
        with torch.no_grad():
            if r_ids is not None and r_mask is not None:
                h_ref_cached = model.text_encoder.encode_one(r_ids, r_mask, r_ttype)
            else:
                h_ref_cached = None
            if model.visual_encoder is not None and imgs is not None:
                h_vis_cached = model.visual_encoder(imgs)
            else:
                h_vis_cached = None

    def _forward_fn(inp_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        bs = inp_ids.size(0)
        ttype_b = ttype.expand(bs, -1) if ttype is not None else None
        if is_siamese:
            h_ans = model.text_encoder.encode_one(inp_ids, attn_mask, ttype_b)
            h_ref_b = h_ref_cached.expand(bs, -1) if h_ref_cached is not None else h_ans
            h_text = model.text_encoder.combine_siamese(h_ref_b, h_ans)
            h_vis_b = h_vis_cached.expand(bs, *h_vis_cached.shape[1:]) if h_vis_cached is not None else None
            has_b = has_img.expand(bs) if has_img is not None else None
            return model.forward_from_features(h_text=h_text, h_vis=h_vis_b, has_image=has_b)
        imgs_b = imgs.expand(bs, *imgs.shape[1:]) if imgs is not None else None
        has_b = has_img.expand(bs) if has_img is not None else None
        return model(
            input_ids=inp_ids,
            attention_mask=attn_mask,
            token_type_ids=ttype_b,
            images=imgs_b,
            has_image=has_b,
        )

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
