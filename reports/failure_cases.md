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

---

# Marking app on real handwritten scripts (D12-D14)

These cases come from the local vision-language marker (`qwen3-vl:8b-instruct`) on 10 real AI341 Assignment 2
scripts, compared with a blind reference marker (Claude). Students are anonymised as in
`experiments/results/summary/real_a2/`; answers are described, not quoted. "Held-out" is the first, untouched run;
"now" is the app after the D14 fixes (tuned on the same scripts).

## Case 7: The reader skips writing at the top of a page
- **Where:** S2, part 8.2 (5 marks): sub-parts (a)-(b) end one page and (c)-(d) start the next.
- **What happened:** the next page's reading began at the heading "8.3" and left out the two sub-parts above it. The
  marker then scored (c) and (d) as unanswered: 3 of 5 against the reference's 5. The same thing happened to 8.2
  for three other students and to whole parts (4.3, 7.2) at the top of a page.
- **Root cause:** the reader drops text above the first clear heading on a page. Shown the top half alone, it
  reads that text.
- **Mitigation (D14):** re-read the top half of the next page when an answer stops before its question's last
  sub-part, or when a part between two answered parts is missing. S2 8.2 is now 5. Recovered text is flagged.

## Case 8: Printed plots read as the question list
- **Where:** S1, a page holding only a printed log-likelihood plot (code output).
- **What happened:** with no handwriting to read, the reader returned the rubric's question texts for 19 parts,
  and the app appended them to the real answers. S1 4.3 got 4 marks against 1.5 because the copied question
  looked like a complete answer.
- **Mitigation (D14):** a piece of read text that is mostly the question's own wording is dropped and flagged once
  per page.

## Case 9: A sideways scan
- **Where:** S10, all 9 pages scanned turned a quarter turn.
- **What happened:** the reader looped on some pages and lost others. Held-out total 67 against the reference's
  90.5; three parts were never found.
- **Mitigation (D14):** landscape pages are turned upright before reading, choosing the quarter turn that gives
  the straighter left margin (no model involved). S10 is now 87.

## Case 10: The marker leaves criteria out
- **Where:** S1, part 4.1 (6 marks, 3 criteria): a long answer, with unrelated code attached at its end.
- **What happened:** the marker's reply assessed only the first criterion. The other two were scored 0 with
  "check manually": 1 of 6 against the reference's 6. Eleven criteria in 7 answers came back like this.
- **Mitigation (D14):** ask once more, naming every criterion, and take only the missing ones: S1 4.1 is now 5.
  The retry made one part worse (S7 6.4: 3.5, matching the reference, became 6), because the retry was more
  lenient than the first reply on the criteria it had skipped.

## Case 11: The marker credits work that is not there (not fixed)
- **Where:** S10, part 5.1 (10 marks): the read answer stops after sub-part (c); (d) and (e) are absent from the
  script too.
- **What happened:** the marker gave full marks for (d) and (e), with reasons like "implied by the context": 10
  against the reference's 6.
- **Tried and rejected:** zeroing marks for sub-parts the answer does not label. It fixed this case but cut 14
  correct parts (23 marks more absolute error), because students label sub-parts in ways the read text does not
  keep. The mark is left to the review screen.

## Case 12: Digits misread inside a worked sum (not fixed)
- **Where:** S6, part 5.1(e): the student evaluates a sum of squares at two points.
- **What happened:** the reader turned one squared term into a repeat of the term before it, so the sums no longer
  add up, and the marker deducted the whole criterion: 8 against the reference's 10.
- **Root cause:** an 8B reader's digit errors in dense working. The marking prompt already tells the marker to
  forgive reading slips when the working around them is consistent; here two numbers changed, so it was not.

## Case 13: The trained scorer as a second opinion
- **Where:** all 10 scripts, held-out run (266 parts scored by both).
- **What happened:** the trained scorer's error was 1.09 marks a part against the VLM's 0.33. Its disagreement flag
  fired on 75 parts; 20 were wrong marks (20 of the 33 wrong marks were caught) and 55 were not.
- **Root cause:** it was trained on typed short answers from two CS courses (case 1-6 limits), and on the scripts
  it sees the VLM's reading of the handwriting, including the reader's errors.
- **Use:** a weak but independent signal. Worth keeping as one input to the risk level; too noisy to trust alone.
