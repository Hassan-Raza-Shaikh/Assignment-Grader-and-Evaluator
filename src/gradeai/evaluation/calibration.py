"""Calibration and rejection (spec §14.2).

- fit_temperature(val_logits, val_labels) -> T   (fit on VALIDATION only)
- reliability_diagram(probs, labels, path)
- choose_threshold(val_conf, val_correct, max_risk) -> threshold
Raw softmax is not calibrated confidence until tested.

TODO (Phase 5).
"""
