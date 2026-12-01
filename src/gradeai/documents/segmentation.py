"""Submission -> per-question answers (spec Module D).

Use question-number/layout cues, then semantic matching against question text for unlabelled blocks.
Handle answers spanning pages and out-of-order answers. Keep page + bbox for every span.
Emit a 'segmentation_uncertain' flag when no confident match is found.

TODO (Phase 6).
"""
