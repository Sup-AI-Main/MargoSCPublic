# MargoSC research materials

Seung Ho Jeon, Arkansas State University. Research materials for *MargoSC: Human-in-the-Loop Semantic Triage for Syllabus-to-Policy Alignment* (IJIET-23936). Version v1.0.0.

Run `python summarize.py` from this directory with Python 3 to regenerate the first-place and top-three counts and mean reciprocal ranks for the catalog and paraphrase tasks. This command uses the saved ranks and the Python standard library.

- `paper/revision_20261016/rankings.json` contains the catalog ranks for 72 queries and ten methods. The model identifiers, snapshot hashes, library versions and execution settings are in `model_metadata.json` alongside it.
- `paper/revision_20260914/data/paraphrase_challenge.json` contains the 24 constructed passages and target IDs. The intended matches lack independent expert adjudication.
- `paper/revision_20260914/results/` contains item ranks for the controlled retrieval and paraphrase tasks, aggregate retrieval metrics, and threshold-crossing summaries. Crossing a threshold measures the scoring rule's behavior.
- `corpus_summary.json` reports the natural-corpus analysis after excluding the two circular business-law files (99 files, 660 outcomes), plus the paired-format statistics for 162 outcome comparisons.
- The Python analysis and extraction sources retain the study directory layout. Machine-specific Python import fallbacks were removed. Full rescoring requires the original inputs, course baselines, model snapshots and dependencies. Institutional syllabi, extracted document text and embedding caches are excluded from this public release.
