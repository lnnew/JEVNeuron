# Verification record

Reviewed on 2026-12-09, against source commit `ee5c542`.

- Re-ran extraction and report rendering; CSV SHA-256 hashes were unchanged.
- Checked every exported ASR/FPR/TPR success count divided by denominator against its stored value.
- Checked RQ3 baseline/edit/oracle and RQ4 baseline/edit ASR denominators agree.
- Checked overlap Jaccard values against set sizes and intersections.
- Confirmed 30 RQ3 method-layout rows, 10 representative rows, 10 RQ4 transfer rows, 15 overlap rows, 30 neuron-ablation rows.
- Confirmed one representative test-budget violation (Llama T4), and one oracle clean-FP-count mismatch (StandardOne T1 A, Method B).
- Checked local links in the report resolve.
- Confirmed RQ1/RQ2 JSON files do not change between `2a47255` and `ee5c542`.
- Ran `git diff --check` for the staged analysis files.

No model inference, new confidence intervals, GPU job, or lab-server connection was performed. Existing confidence intervals are quoted, not recalculated. Source JSONs and the repository's root README remain unchanged.
