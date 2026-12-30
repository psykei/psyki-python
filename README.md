# PSyKI documentation site

GitHub Pages serves this branch directly. Preview with `python -m http.server 8000 --bind 127.0.0.1` at its root. The CSS, JavaScript and licensed fonts are local. No build step is needed.

The demo reads the recorded examples/adult_pareto.json from the main branch, copied here as adult_pareto.json. Update it together with the fallback numbers, source links and selection protocol in index.html. Check baseline and selected results, the validation chart and all ten table rows.

The former Jekyll theme and posts are kept for reference. The previous manual workflow lives in `archive/`. Static redirects preserve old documentation links.

The library reads the versioned publications.json snapshot on this branch. The monthly workflow proposes additions via pull requests. Check titles, evidence and links before merging. See [crawler instructions](https://github.com/psykei/psyke-python/blob/5f27a2ae070fde5d88d2b3975d0a89bce9723c2f/tools/README.md).
