# Local OCR / reader comparison on real handwriting (D12)

Question: would a dedicated OCR model read the real AI341 scripts better than the app's reader (qwen3-vl:8b-instruct),
especially symbols that look like other symbols in a student's hand?

Setup: 7 crops (about half a page each) from 3 of the 6 real scripts (S1, S2, S3), all run locally (Ollama, or
transformers on the Apple GPU for Unlimited-OCR). Each crop was checked against Claude's own reading:

- **content**: 44 key phrases and numbers that a correct reading contains;
- **ambiguous**: 18 symbols that look like another symbol in that handwriting: z written like 2, x like n or π,
  u like 4 or y, ∂ like δ or d.

| Reader | Content found | Look-alike symbols right | Seconds per crop |
|---|---|---|---|
| deepseek-ocr | 41/44 | **8/18** | 14 |
| glm-ocr | **43/44** | 4/18 | **12** |
| qwen3-vl:30b-a3b-instruct | 34/44 | 6/18 | 18 |
| baidu/Unlimited-OCR ("document parsing") | 31/44 | 6/18 | 54 |
| qwen3-vl:8b-instruct (current) | 39/44 | 5/18 | 37* |
| qwen3-vl:8b-instruct + notation in prompt | 37/44 | 5/18 | 50* |
| mistral-small3.2:24b | 39/44 | 5/18 | 54 |

\* shared the GPU with a marking replay, so slower than alone.

Reading of the results:

- **No reader separates the look-alike symbols reliably.** The best, deepseek-ocr, got 8 of 18. Every model mostly
  reads the shape that is on the page, so a z written as 2 comes out as 2. With 18 symbols from 3 students, a
  difference of 1 to 3 is within noise.
- Telling the current reader the assignment's notation did not help (5/18 either way).
- glm-ocr and deepseek-ocr are the fastest and the most complete on ordinary content. They return plain text only,
  though, while the app needs answers split by question part, so either would be an extra first pass, not a
  replacement.
- Unlimited-OCR is built for long printed documents. On lined handwritten paper it invented tables and fractions,
  and with a "Free OCR." prompt (not in its documentation) it returned nothing for 5 of the 7 crops.
- What recovered the marks lost to misreading was the marking side: the tolerant marking prompt (D12) cut the mean
  error on a student's total from 6.7 to 2.5 marks on the same 6 scripts.

Limits: these are Claude's readings, not instructor ground truth; there are only 7 crops from 3 students; and
the checks are on normalised text, so formatting does not count against a model. Raw outputs stay in the
git-ignored scratch area because they contain student work. `metrics.json` holds the per-symbol results.
