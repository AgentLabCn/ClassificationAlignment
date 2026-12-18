"""Recalculate the OAEI quality and cost tables from archived evaluation outputs."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = ("mini", "303304", "g5")
METHODS = ("B2", "BERTMap", "KROMA", "B5", "B6", "B7", "M1")
RELATIONS = ("=", ">", "<")


def read_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def score(rows):
    values = []
    for relation in RELATIONS:
        reference = sum(r["reference"] == relation for r in rows)
        predicted = sum(r["prediction"] == relation for r in rows)
        correct = sum(r["reference"] == r["prediction"] == relation for r in rows)
        values.append((reference, predicted, correct))
    support, predicted, correct = map(sum, zip(*values))
    relation_scores = [
        (100 * hit / found if found else None, 100 * hit / ref, 2 * hit / (found + ref))
        for ref, found, hit in values
    ]
    return {
        "rra": 100 * predicted / support,
        "relations": relation_scores,
        "direction_accuracy": 100 * (values[1][2] + values[2][2]) / (values[1][0] + values[2][0]),
        "rta": 100 * correct / support,
        "macro_f1": sum(row[2] for row in relation_scores) / 3,
    }


def main():
    rows = read_csv("predictions.csv")
    assert len(rows) == 265 * len(METHODS)
    cost = read_csv("cost.csv")
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        assert [sum(r["task"] == task for r in selected) for task in TASKS] == [67, 51, 147]
        pooled = score(selected)
        print(method, "RRA", f'{pooled["rra"]:.2f}', "Equivalence F1", f'{pooled["relations"][0][2]:.4f}')
        if method not in ("BERTMap", "KROMA"):
            print("  Macro-F1 by task:", *(f'{score([r for r in selected if r["task"] == t])["macro_f1"]:.4f}' for t in TASKS))
            print("  Pooled Macro-F1, RTA:", f'{pooled["macro_f1"]:.4f}', f'{pooled["rta"]:.2f}')
        if method in ("B5", "B6", "B7", "M1"):
            records = [r for r in cost if r["method"] == method]
            print("  30B calls by task:", *(r["holdout_30B_calls"] for r in records),
                  "Minutes:", f'{sum(float(r["holdout_30B_seconds"]) for r in records) / 60:.2f}')


if __name__ == "__main__":
    main()
