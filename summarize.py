"""Aggregate the deposited catalog and paraphrase ranks using Python 3."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
catalog = json.loads((root / "paper/revision_20261016/rankings.json").read_text())
with (root / "paper/revision_20260914/results/paraphrase_ranks.csv").open() as stream:
    paraphrases = list(csv.DictReader(stream))
for task, rows, key in [("Catalog", catalog, "method"), ("Paraphrases", paraphrases, "config")]:
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(float(row["rank"]))
    print(task, "| method | items | first | top three | mean reciprocal rank")
    for method, ranks in sorted(groups.items()):
        print(task, method, len(ranks), sum(r <= 1 for r in ranks),
              sum(r <= 3 for r in ranks), round(mean(1 / r for r in ranks), 4), sep=" | ")
