"""Run one M1 stage at a time. Only ontology inputs are read by this entry point."""

import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3
import time

HERE = Path(__file__).resolve().parent
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS root(a TEXT, b TEXT, keep INTEGER, confidence INTEGER, reason TEXT, raw TEXT, seconds REAL, PRIMARY KEY(a,b));
CREATE TABLE IF NOT EXISTS screened(a TEXT PRIMARY KEY, count INTEGER, calls INTEGER, model_seconds REAL);
CREATE TABLE IF NOT EXISTS coarse_output(a TEXT, b TEXT, relation TEXT, reason TEXT, PRIMARY KEY(a,b));
CREATE TABLE IF NOT EXISTS candidate(a TEXT, b TEXT, coarse_relation TEXT, PRIMARY KEY(a,b));
CREATE TABLE IF NOT EXISTS final(a TEXT, b TEXT, relation TEXT, raw TEXT, calls INTEGER, model_seconds REAL, PRIMARY KEY(a,b));
"""


def inputs(path):
    return tuple(
        {
            n["id"]: n
            for n in json.loads((path / (s + ".json")).read_text(encoding="utf-8"))
        }
        for s in ("source", "target")
    )


def export_stage(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)


def branches(nodes):
    return [n for n in nodes.values() if n["is_branch"]]


def retained_targets(source, targets, kept):
    return [
        target
        for target in targets.values()
        if target["bypass_pruning"]
        or any(
            (a, b) in kept for a in source["branch_ids"] for b in target["branch_ids"]
        )
    ]


def record_setting(db, key, value):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    if row and row[0] != value:
        raise ValueError(
            f"This run uses a different {key}. Use the original setting or a new run directory."
        )
    db.execute("INSERT OR IGNORE INTO meta VALUES(?,?)", (key, value))
    db.commit()


def fingerprint(path):
    h = hashlib.sha256()
    for f in [path / "source.json", path / "target.json", path / "task.json"] + [
        HERE / n for n in ("run.py", "prune.py", "coarse.py", "refine.py")
    ]:
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def root_prompt(mod, a, b):
    return mod.PRUNING_PROMPT.format(
        category_a_name=a["name"],
        category_a_path=a["path"],
        category_a_description=a["desc"],
        category_b_name=b["name"],
        category_b_path=b["path"],
        category_b_description=b["desc"],
    )


def prune_stage(db, src, tgt, model, device):
    import prune as mod

    done = set(db.execute("SELECT a,b FROM root"))
    pairs = [
        (a, b)
        for a in branches(src)
        for b in branches(tgt)
        if (a["id"], b["id"]) not in done
    ]
    if pairs:
        mod.load(model, device)
    for i, (a, b) in enumerate(pairs, 1):
        started = time.perf_counter()
        raw = mod.call_local_model(root_prompt(mod, a, b))
        elapsed = time.perf_counter() - started
        result = mod.parse_response(raw, a["name"], b["name"])
        with db:
            db.execute(
                "INSERT INTO root VALUES(?,?,?,?,?,?,?)",
                (
                    a["id"],
                    b["id"],
                    int(result["should_keep"]),
                    result["confidence"],
                    result["reason"],
                    raw,
                    elapsed,
                ),
            )
        print(f"Root decisions written this run: {i}/{len(pairs)}", flush=True)


def check_roots(db, src, tgt):
    expected = {(a["id"], b["id"]) for a in branches(src) for b in branches(tgt)}
    if set(db.execute("SELECT a,b FROM root")) != expected:
        raise RuntimeError("Root decisions are incomplete. Finish prune first.")


def check_screened(db, src, tgt):
    check_roots(db, src, tgt)
    kept = set(db.execute("SELECT a,b FROM root WHERE keep=1"))
    observed = dict(db.execute("SELECT a,count FROM screened"))
    expected = {i: len(retained_targets(n, tgt, kept)) for i, n in src.items()}
    if observed != expected:
        raise RuntimeError(
            "The screened pairs do not cover all retained branches. Finish coarse first."
        )


def coarse_stage(db, src, tgt, model, device):
    import coarse as mod

    check_roots(db, src, tgt)
    kept = set(db.execute("SELECT a,b FROM root WHERE keep=1"))
    done = {r[0] for r in db.execute("SELECT a FROM screened")}
    mod.LLM_CONFIG.update(model_path=model, device=device)
    for i, (sid, a) in enumerate(src.items(), 1):
        if sid in done:
            continue
        targets = retained_targets(a, tgt, kept)
        mod.load_llm_model()
        calls, secs = mod._LLM_CALL_COUNT, mod._LLM_TOTAL_TIME
        matches, _, rows, failed = mod.process_single_gpc(a, targets, False, i)
        if failed or [r["gb_id"] for r in rows] != [b["id"] for b in targets]:
            raise RuntimeError(
                f"Unresolved coarse batch at {sid}. See log. Source left pending."
            )
        with db:
            db.executemany(
                "INSERT INTO coarse_output VALUES(?,?,?,?)",
                ((sid, r["gb_id"], r["relation"], r["reason"]) for r in rows),
            )
            db.executemany(
                "INSERT INTO candidate VALUES(?,?,?)",
                ((sid, r["gb_id"], r["relation"]) for r in matches),
            )
            db.execute(
                "INSERT INTO screened VALUES(?,?,?,?)",
                (
                    sid,
                    len(targets),
                    mod._LLM_CALL_COUNT - calls,
                    mod._LLM_TOTAL_TIME - secs,
                ),
            )
        print(f"Screened source {i}/{len(src)}", flush=True)
    check_screened(db, src, tgt)


def refine_stage(db, src, tgt, model, device):
    import refine as mod

    mod.REFINE_LLM_CONFIG.update(model_path=model, device=device)
    todo = """SELECT c.a,c.b FROM candidate c LEFT JOIN final f ON c.a=f.a AND c.b=f.b
              WHERE f.a IS NULL ORDER BY c.a,c.b"""
    if db.execute(todo + " LIMIT 1").fetchone():
        mod.load_refine_llm()
    for i, (a, b) in enumerate(db.execute(todo).fetchall(), 1):
        prompt = mod.build_refine_prompt(src[a], tgt[b])
        before = mod._LLM_TOTAL_TIME
        for attempt in range(mod.RUN_CONFIG["retry_times_on_parse_fail"] + 1):
            raw = mod._refine_generate(
                mod.enforce_retry_prompt(prompt) if attempt else prompt
            )
            parsed = mod.parse_refine_output(raw)
            if parsed:
                break
        if not parsed:
            raise RuntimeError(
                f"Unresolved refinement {a}, {b}; pair left pending. Last output: {raw[-600:]}"
            )
        with db:
            db.execute(
                "INSERT INTO final VALUES(?,?,?,?,?,?)",
                (a, b, parsed.relation, raw, attempt + 1, mod._LLM_TOTAL_TIME - before),
            )
        if i % 50 == 0:
            print(f"Refined {i} pairs this run", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prune", "coarse", "refine"))
    p.add_argument("--inputs", type=Path, default=HERE / "inputs")
    p.add_argument("--output", type=Path, default=HERE / "results")
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if not args.model.is_dir():
        p.error(f"Model directory does not exist: {args.model}")
    src, tgt = inputs(args.inputs)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with sqlite3.connect(args.output / "predictions.sqlite") as db:
            db.executescript(SCHEMA)
            record_setting(db, "inputs_and_code", fingerprint(args.inputs))
            model = str(args.model.resolve())
            record_setting(db, "8B" if args.stage != "refine" else "30B", model)
            {"prune": prune_stage, "coarse": coarse_stage, "refine": refine_stage}[
                args.stage
            ](db, src, tgt, model, args.device)
            if args.stage == "prune":
                check_roots(db, src, tgt)
                kept = set(db.execute("SELECT a,b FROM root WHERE keep=1"))
                retained = sum(
                    len(retained_targets(n, tgt, kept)) for n in src.values()
                )
                print(
                    f"Candidate pairs entering coarse: {retained:,} of {len(src) * len(tgt):,}"
                )
                export_stage(
                    args.output / "root_decisions.csv",
                    [
                        "cornell_uri",
                        "washington_uri",
                        "keep",
                        "confidence",
                        "reason",
                        "raw",
                        "seconds",
                    ],
                    db.execute(
                        "SELECT a,b,keep,confidence,reason,raw,seconds FROM root ORDER BY a,b"
                    ),
                )
            if args.stage == "coarse":
                export_stage(
                    args.output / "coarse_candidates.csv",
                    ["cornell_uri", "washington_uri", "coarse_relation"],
                    db.execute(
                        "SELECT a,b,coarse_relation FROM candidate ORDER BY a,b"
                    ),
                )
            for table in ("root", "screened", "candidate", "final"):
                print(table, db.execute("SELECT COUNT(*) FROM " + table).fetchone()[0])


if __name__ == "__main__":
    main()
