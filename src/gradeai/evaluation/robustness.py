"""Perturbation suite (spec §14.1).

Text: OCR-style character noise, truncation, paraphrase (from a stored paraphrase set, not generated on the fly).
Image: Gaussian blur, JPEG compression, image removal.
Each perturbation: f(example, severity, seed) -> example. Report degradation vs clean test.

TODO (Phase 5).
"""
