# Failure cases (≥ 5 required, spec §14.4)

> **Status:** structured template ready. Populate every case from real model predictions (`predictions_test.csv`, `robustness.csv`, or `predictions_shifted.csv`) after running training in Colab. Never fabricate predictions or root causes.

For every case, record:
- **Input & expected outcome** (question_id, answer excerpt, rubric criterion, human score)
- **Actual outcome** (predicted level, expected marks, calibrated confidence, review flag)
- **Root cause**
- **Impact**
- **Proposed mitigation**
- **Was the mitigation tested?**

---

## Case 1: Correct alternative solution marked wrong
- **Input & expected outcome:** _TBD after test predictions_
- **Actual outcome:** _TBD_
- **Root cause:** _TBD_
- **Impact:** _TBD_
- **Proposed mitigation:** _TBD_
- **Mitigation tested?** No

## Case 2: Diagram with correct structure but unusual layout
- **Input & expected outcome:** _TBD after multimodal predictions_
- **Actual outcome:** _TBD_
- **Root cause:** _TBD_
- **Impact:** _TBD_
- **Proposed mitigation:** _TBD_
- **Mitigation tested?** No

## Case 3: Handwriting / noisy text misread by OCR
- **Input & expected outcome:** _TBD after `ocr_noise` perturbation run_
- **Actual outcome:** _TBD_
- **Root cause:** _TBD_
- **Impact:** _TBD_
- **Proposed mitigation:** _TBD_
- **Mitigation tested?** No

## Case 4: Partially correct numerical / multi-step solution under-credited
- **Input & expected outcome:** _TBD after test predictions_
- **Actual outcome:** _TBD_
- **Root cause:** _TBD_
- **Impact:** _TBD_
- **Proposed mitigation:** _TBD_
- **Mitigation tested?** No

## Case 5: Confidently wrong mark on an unfamiliar / OOD answer
- **Input & expected outcome:** _TBD after single-shot shifted evaluation_
- **Actual outcome:** _TBD_
- **Root cause:** _TBD_
- **Impact:** _TBD_
- **Proposed mitigation:** _TBD_
- **Mitigation tested?** No
