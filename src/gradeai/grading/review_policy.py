"""Decide accept vs human review (spec §15).

Triggers: calibrated confidence < threshold, low OCR confidence, segmentation uncertain, unsupported
diagram, model/verifier conflict, maths parse failure, OOD input. Return the list of triggered reasons.

TODO (Phase 5/6).
"""
