"""Generate and score paired MiniMax-H3 reference swaps from ComfyUI outputs."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


def read_rows(path: Path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_rows(path: Path, rows):
    with path.open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(source: Path, output: Path, seed: int):
    pairs = read_rows(source)
    if len(pairs) < 50:
        raise ValueError("Use at least 50 distinct reference pairs.")
    seen_cases, seen_pairs = set(), set()
    rows = []
    for i, pair in enumerate(pairs):
        case_id, first, second = pair["case_id"], pair["ref_a"], pair["ref_b"]
        style = pair.get("marker", "Picture")
        if style not in {"Picture", "Subject"}:
            raise ValueError(f"{case_id}: marker must be Picture or Subject.")
        pair_id = frozenset((first, second))
        if not case_id or case_id in seen_cases or len(pair_id) != 2 or pair_id in seen_pairs:
            raise ValueError(f"{case_id}: each case needs a unique ID and two distinct references.")
        seen_cases.add(case_id)
        seen_pairs.add(pair_id)
        # Keep reference order and random seed fixed. Only the instruction changes.
        definitions = "<Subject 1> is the subject in <Picture 1>. <Subject 2> is the subject in <Picture 2>. " if style == "Subject" else ""
        for index, expected in enumerate((first, second), 1):
            rows.append({"output_id": f"{case_id}:{index}", "case_id": case_id, "marker": style,
                         "ref_a": first, "ref_b": second, "seed": seed + i,
                         "prompt": f"{definitions}Show only <{style} {index}>'s subject. Preserve its identity.",
                         "expected_reference": expected})
    write_rows(output, rows)


def score(manifest: Path, judgments: Path):
    cases = read_rows(manifest)
    results = read_rows(judgments)
    by_output = {r["output_id"]: r for r in results}
    expected = {r["output_id"] for r in cases}
    if set(by_output) != expected or len(by_output) != len(results):
        raise ValueError("Supply exactly one blinded judgment for every output in the manifest.")
    grouped: dict[str, list[bool]] = {}
    markers = {}
    for case in cases:
        row = by_output[case["output_id"]]
        selection = row["selected_reference"]
        if selection not in (case["ref_a"], case["ref_b"], None):
            raise ValueError(f"{case['output_id']}: ambiguous or unusable output must be null.")
        grouped.setdefault(case["case_id"], []).append(selection == case["expected_reference"])
        markers[case["case_id"]] = case["marker"]
    if len(grouped) < 50 or any(len(swaps) != 2 for swaps in grouped.values()):
        raise ValueError("Expected at least 50 pairs, each scored in both directions.")
    passed, totals = Counter(), Counter()
    for case, outcomes in grouped.items():
        marker = markers[case]
        totals[marker] += 1
        passed[marker] += int(all(outcomes))
    n, wins = len(grouped), sum(passed.values())
    return {"pairs": n, "correct_swaps": wins, "accuracy": wins / n,
            "above_90_percent": 100 * wins > 90 * n,
            "by_marker": {k: {"pairs": totals[k], "correct_swaps": passed[k]} for k in sorted(totals)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("pairs", type=Path)
    prep.add_argument("manifest", type=Path)
    prep.add_argument("--seed", type=int, default=21417)
    eval_parser = commands.add_parser("score")
    eval_parser.add_argument("manifest", type=Path)
    eval_parser.add_argument("judgments", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.pairs, args.manifest, args.seed)
    else:
        print(json.dumps(score(args.manifest, args.judgments), indent=2))


if __name__ == "__main__":
    main()
