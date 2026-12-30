# PSyKI documentation site

GitHub Pages serves this branch directly. Preview with `python -m http.server 8000 --bind 127.0.0.1` at its root. The CSS, JavaScript and licensed fonts are local. No build step is needed.

The hand viewer loads predictions from [poker_comparison.json](poker_comparison.json). Reproduce the 90 runs with [poker_comparison.py](poker_comparison.py) using the versions and instructions at the top of the file. The script uses additive KILL in 0.7.0 and can read the original datasets and rules locally or download them. It checks every input file before training. Training, evaluation and the viewer preserve the UCI suit/rank sequence and raw values. The loader checks a separate digest of the ten input columns. Starting from the original CSV rows, hash the concatenated bytes of `struct.pack("<10f", *map(int, row[:10]))` using SHA-256. Run with `--first-seed` for the three models shown in the viewer. This writes `poker_preview.json` and leaves the full report intact.

Run `python tools/check_poker.py` to validate the saved metrics and scores. Pass the original `poker-test.csv` and `poker-train.csv` paths in that order to verify the two input matrices, sample cards and labels. Check both radio choices on the same hand, all ten classes, both directions of disagreement and the next/previous wraparound. Compare accuracy, per-class recall, macro F1 and seed-specific errors with the JSON. The error comparison is computed from paired runs. Update the description, overlap counts and interpretation in index.html if changing the protocol. The smaller [poker.py](poker.py) example demonstrates injection on four training hands with a binary suit target. Keep the inline copy identical and check that the rounded first-hand scores match the training example in the guide.

The organisation logo in [brand/](brand/) uses the letter paths and colours from both project marks. The horizontal SVGs have transparent backgrounds. Use the square 1024 px PNGs for avatars. The PSyKE footer carries the same light-background SVG.

The second demo reads the recorded examples/adult_pareto.json from the main branch, copied here as adult_pareto.json. Update it together with the fallback numbers, source links and selection protocol in index.html. Check baseline and selected results, the validation chart and all ten table rows.

The former Jekyll theme and posts are kept for reference. The previous manual workflow lives in `archive/`. Static redirects preserve old documentation links.

The library reads the versioned publications.json snapshot on this branch. The monthly workflow proposes additions via pull requests. Check titles, evidence and links before merging. See [crawler instructions](https://github.com/psykei/psyke-python/blob/5f27a2ae070fde5d88d2b3975d0a89bce9723c2f/tools/README.md).
