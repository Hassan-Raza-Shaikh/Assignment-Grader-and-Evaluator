# Failure Cases & Error Analysis (`ablation2_text_image_seed1_20261203-032721`)

All 6 cases below are concrete predictions from the best validation-QWK model (`ablation2_text_image_seed1_20261203-032721`, `val_qwk = 0.1941`, `test_qwk = 0.1495`) evaluated on the held-out `test` split (n = 637, 26 high-cost errors where `true_level <= 1` and `pred_level >= 3`). Under class imbalance (`442/637` test examples are Level 4; only `32/637` are Levels 0–1), uncalibrated softmax confidences are sharp (val ECE `0.2640` -> `0.0603` after Temperature Scaling with `T = 3.2038`).

---

## Case 1 — High-Cost Over-Prediction: Protocol vs. Header Scope Confusion (`saf_comm_net`)
- **Example ID:** `saf:saf_be2e094e4b:7b0a7fdbe8c44e2c87b6e1a36000d95c:C1`
- **Source / Modality:** `saf_comm_net` (text-only)
- **Question:** *"State at least 4 of the differences shown in the lecture between the UDP and TCP headers."*
- **Gold score & level:** `0.125 / 1.0` -> **Level 0**
- **Predicted level & max prob:** **Level 4** (`prob_4 = 0.9968` uncalibrated)
- **Raw student answer snippet:** `"- Header size: UDP header size is 8 Bytes. TCP has 20 Bytes - UDP has no flow control. TCP does. - UDP has no error control..."`
- **Root cause:** Student listed valid UDP vs. TCP *protocol* differences rather than *header-field* differences (and missed variable TCP length 20–60 bytes). The frozen Siamese MiniLM encoder sees heavy keyword overlap (`UDP`, `TCP`, `header`, `8 Bytes`, `20 Bytes`) and high cosine similarity with the reference answer, ignoring the rubric distinction between header fields and transport-layer behavior.
- **Mitigation:** Fine-tune cross-encoder layers on rubric-specific negative pairs (or augment with explicit criterion-matching clauses) and apply Temperature Scaling (`T = 3.2038`) + rejection threshold (`0.6422`) rather than trusting raw `prob_4`.

---

## Case 2 — High-Cost Over-Prediction: Opposite Quantifier in Ultra-Short Answer (`mohler2011`)
- **Example ID:** `mohler:mohler_E02.Q05:A00:C1`
- **Source / Modality:** `mohler2011` (text-only)
- **Question:** *"How many constructors can be created for a class?"* | **Reference:** *"Unlimited number."*
- **Gold score & level:** `0.0 / 5.0` -> **Level 0**
- **Predicted level & max prob:** **Level 4** (`prob_4 = 0.6484` uncalibrated)
- **Raw student answer:** `"Just one per class."`
- **Root cause:** Both reference (*"Unlimited number."*) and student (*"Just one per class."*) map to nearly identical regions in a frozen bi-encoder sentence embedding space ("cardinality count of something"), while lacking negation/contradiction cross-attention.
- **Mitigation:** Cross-attention NLI/contradiction features or deterministic verifier checks for numeric/quantifier questions; Temperature Scaling pulls calibrated confidence down so the answer is routed to human review.

---

## Case 3 — High-Cost Over-Prediction: Plausible Domain Jargon Masking Wrong Definition (`saf_comm_net`)
- **Example ID:** `saf:saf_a4cf3c0192:ec8c603b451f4ee097142d6abe1e760b:C1`
- **Source / Modality:** `saf_comm_net` (text-only)
- **Question:** *"What is 'frame bursting'? Also, give 1 advantage and disadvantage compared to the carrier extension."*
- **Gold score & level:** `0.0 / 1.0` -> **Level 0**
- **Predicted level & max prob:** **Level 4** (`prob_4 = 0.8208` uncalibrated)
- **Raw student answer snippet:** `"Frame bursting is a Transmission technique which is used to increase the Transmission rate... Advantage: the number of collision chances is reduced. Disadvantage: Frame Bursting does not address the primary goal of reducing the header Overhead."`
- **Root cause:** Student matched the exact three-part template (`Frame bursting / Advantage / Disadvantage`) and dense networking vocabulary (`data link layer`, `collision`, `header overhead`), yet gave factually inverted mechanics (frame bursting concatenates multiple small frames in one transmission; it reduces framing overhead at the cost of buffering delay).
- **Mitigation:** Criterion-decomposed NLI scoring (evaluating definition, advantage, and disadvantage as separate boolean rubric claims) instead of a single pooled embedding similarity vector.

---

## Case 4 — Multimodal Over-Prediction: Self-Conflicting Explanation Routed to Review (`saf_comm_net` + Crop)
- **Example ID:** `saf:saf_a2698cb3d4:5e0e897a38dc46dc94038c873d260e8a:C1`
- **Source / Modality:** `saf_comm_net` + synthetic crop (`crops/rendered/82f31d5f4a7e.png`)
- **Question:** *"WHAT is the purpose of Reverse Path Forwarding and Reverse Path Broadcast? HOW do they work?"*
- **Gold score & level:** `0.1 / 1.0` -> **Level 0** (missing optimal unicast path check and self-contradictory RPB clause per human feedback)
- **Predicted level & max prob:** **Level 4** (`prob_4 = 0.4812` uncalibrated; **flagged for human review** below threshold `0.6422`)
- **Root cause:** With frozen `MobileNetV3-Small` features concatenated onto frozen MiniLM features, visual features from synthetic rendered-text crops add slight aggregate QWK signal (`0.1941` vs `0.1431` baseline) but cannot detect internal logical self-contradictions inside a dense paragraph.
- **Mitigation:** Selective prediction already catches this example (`max_prob < 0.6422`), preventing an automated high-cost false pass in production.

---

## Case 5 — False-Low Under-Prediction: Behavioral Paraphrase vs. Terse Reference (`mohler2011`)
- **Example ID:** `mohler:mohler_E03.Q02:A22:C1`
- **Source / Modality:** `mohler2011` (text-only)
- **Question:** *"What is the scope of global variables?"* | **Reference:** *"File scope."*
- **Gold score & level:** `4.5 / 5.0` -> **Level 4**
- **Predicted level & max prob:** **Level 2** (`prob_2 = 0.9725` uncalibrated)
- **Raw student answer:** `"throughout the execution of the program"`
- **Root cause:** Reference is a terse 2-word terminology label (*"File scope."*), whereas the student described the operational lifetime/visibility without lexical overlap (`file`, `scope`). In Siamese vector comparison `(h_ref, h_ans, |h_ref - h_ans|, h_ref * h_ans, cos)` without question context inside the sequence encoder, a 2-word reference vs. 6-word paraphrase diverges strongly.
- **Mitigation:** Prepend `question_text` into both `ref` and `ans` encoder inputs (`Q + ref` vs `Q + ans`) or evaluate multi-reference answer keys.

---

## Case 6 — False-Low Under-Prediction: Bullet-Point List Without Contrast Connectives (`saf_comm_net`)
- **Example ID:** `saf:saf_be2e094e4b:f8c7ddec017441f7b3aa4044fefb55fa:C1`
- **Source / Modality:** `saf_comm_net` (text-only)
- **Question:** *"State at least 4 of the differences ... between the UDP and TCP headers."*
- **Gold score & level:** `0.5 / 1.0` -> **Level 2** (partially correct per grader: lists TCP fields without stating UDP vs. TCP contrast)
- **Predicted level & max prob:** **Level 0** (`prob_0 = 0.9584` uncalibrated)
- **Raw student answer:** `"Sequence Number\nAcknowledgment Number (Ack. No.)\nHL/RESV/Flags\nUrgent Pointer"`
- **Root cause:** Student omitted the words `TCP` and `UDP` and used terse abbreviations (`HL/RESV`), leaving weak cosine alignment with the multi-sentence rubric reference.
- **Mitigation:** Rubric-level checklist matching for individual header-field terms + domain-specific acronym expansion (`HL -> Header Length`, `RESV -> Reserved`).
