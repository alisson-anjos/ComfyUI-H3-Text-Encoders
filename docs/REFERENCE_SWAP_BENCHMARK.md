# MiniMax-H3 reference swap benchmark

Use at least 50 distinct reference pairs outside calibration and adapter training. Include both Picture and Subject prompts. References within a pair should be visually distinct, with enough variation across pairs that position, background, or a dominant color cannot determine the answer.

Create a JSONL file with unique `case_id` and the two reference file names. Set `marker` to `Picture` or `Subject`. For example:

```json
{"case_id":"case-001","ref_a":"heldout/a.jpg","ref_b":"heldout/b.jpg","marker":"Subject"}
```

Generate the manifest:

```sh
python scripts/reference_swap_benchmark.py prepare pairs.jsonl manifest.jsonl
```

Render both prompts per case in the same H3 workflow. Keep the two reference images in the same order, initial seed, model, sampler, steps and resolution. Repeat with the original H3 encoder, the ridge key, and the adapter bundle. Record the adapter strengths. Save each result under its `output_id` and conceal the adapter settings and expected reference from the evaluator. The evaluator should compare the result with both references and answer with the file name of the subject shown, or null if ambiguous or both subjects appear.

```json
{"output_id":"case-001:1","selected_reference":"heldout/a.jpg"}
```

Run `python scripts/reference_swap_benchmark.py score manifest.jsonl judgments.jsonl` for each variant. A pair counts as correct only if both directions use the intended reference. For 50 pairs, strictly above 90% is at least 46 correct. Compare with the original H3 result and inspect the per-marker counts before choosing a variant. A change to a conditioning tensor or an embedding MSE score is not a generation result.
