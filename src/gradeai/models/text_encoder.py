"""Text encoder: wraps a small pretrained transformer (MiniLM / TinyBERT).

Input: question, rubric criterion (+ reference answer if any), student answer, packed into one
sequence, e.g. '[CLS] criterion [SEP] reference [SEP] answer [SEP]'. Output: pooled vector h_text.
Config keys: model.text_encoder, model.max_length.

TODO (Phase 2): implement TextEncoder(nn.Module) with forward(input_ids, attention_mask) -> h_text.
Check and log the parameter count; the whole model budget is <= 25M params.
"""
