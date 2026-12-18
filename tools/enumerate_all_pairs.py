#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Enumerate the full Cartesian product of source and target categories.

This script generates the complete pair table (1,055 x 357 = 376,635 pairs)
for the single-stage brute-force baseline (B7, food/reference_implementations/
b7_candidate.py). The output column layout matches what b7_candidate.py expects.
"""

import json
import os
import sys

import pandas as pd

GPC_JSON = os.environ.get("GPC_JSON", "data/GPC.json")
GB_JSON = os.environ.get("GB_JSON", "data/GB.json")
OUTPUT_XLSX = os.environ.get("OUTPUT_XLSX", "./experiment_inputs/all_pairs_376635.xlsx")


def load_nodes(path):
    with open(path, "r", encoding="utf-8") as f:
        nodes = json.load(f)
    if not isinstance(nodes, list):
        raise ValueError(f"{path}: expected a JSON list of nodes")
    return nodes


def main():
    gpc = load_nodes(GPC_JSON)
    gb = load_nodes(GB_JSON)
    rows = []
    for a in gpc:
        for b in gb:
            rows.append(
                {
                    "GPC分类体系类别名": a.get("name", ""),
                    "GB分类体系类别名": b.get("name", ""),
                    "GPC路径": a.get("path", ""),
                    "GB路径": b.get("path", ""),
                    "GPC描述": a.get("description", ""),
                    "GB描述": b.get("description", ""),
                }
            )
    os.makedirs(os.path.dirname(OUTPUT_XLSX) or ".", exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_excel(OUTPUT_XLSX, index=False)
    print(f"wrote {len(df)} pairs to {OUTPUT_XLSX}")


if __name__ == "__main__":
    sys.exit(main())
