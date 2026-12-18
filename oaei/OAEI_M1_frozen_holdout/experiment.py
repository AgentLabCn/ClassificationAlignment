"""Run M1 or the direct-judgment control on pairs with hidden relation labels."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("task", choices=["mini", "303304", "g5"])
parser.add_argument("method", choices=["M1", "B7", "B5", "B6"])
parser.add_argument("stage", choices=["check", "retrieve", "prune", "coarse", "refine", "score"])
args = parser.parse_args()
task = ROOT/"tasks"/args.task
sys.path.insert(0,str(task))
import run

def read(name):
    return json.loads((task/name).read_text())

src,tgt = run.inputs(task)
pairs = {tuple(p) for p in read("pairs.json")}
targets = defaultdict(list)
branches = set()
for a,b in sorted(pairs):
    targets[a].append(tgt[b])
    if not (src[a]["bypass_pruning"] or tgt[b]["bypass_pruning"]):
        branches.update((i,j) for i in src[a]["branch_ids"] for j in tgt[b]["branch_ids"])
if args.stage == "check":
    print(args.task, "queries",len(pairs),"required branch pairs",len(branches))
    sys.exit()

def available(db):
    root = {(a,b):keep for a,b,keep in db.execute("SELECT a,b,keep FROM root")}
    if root.keys()!=branches:
        raise ValueError("Incomplete pruning")
    return {a:[b for b in group if src[a]["bypass_pruning"] or b["bypass_pruning"] or
               any(root[i,j] for i in src[a]["branch_ids"] for j in b["branch_ids"])]
            for a,group in targets.items()}

def score(db):
    truth = {(a,b):r for a,b,r in read("answers.json")}
    if truth.keys()!=pairs:
        raise ValueError("Reference and query IDs differ")
    final = {(a,b):r for a,b,r in db.execute("SELECT a,b,relation FROM final")}
    survivors = {x for x in db.execute("SELECT a,b FROM candidate")}
    if final.keys()!=survivors:
        raise ValueError("Incomplete refinement")
    symbols={"等价":"=", "包含":">", "被包含":"<", "无":"none"}
    pred = {p:symbols[final[p]] if p in final else "none" for p in pairs}
    by_type={}
    for r in ("=",">","<"):
        n=sum(v==r for v in truth.values())
        k=sum(v==r for v in pred.values())
        h=sum(pred[p]==truth[p]==r for p in pairs)
        by_type[r]=dict(reference=n,predicted=k,correct=h,precision=h/k if k else 0,
                        recall=h/n if n else 0,F1=2*h/(n+k) if n+k else 0)
    report=dict(total=len(pairs),retained_by_pruning=sum(map(len,available(db).values())) if args.method=="M1" else None,
                entered_judgment=len(survivors),returned_mapping=sum(v!="none" for v in pred.values()),
                typed_accuracy=sum(pred[p]==truth[p] for p in pairs)/len(pairs),
                by_relation=by_type,macro_F1=sum(x["F1"] for x in by_type.values())/3)
    with (out/"predictions.csv").open("w") as f:
        w=csv.writer(f); w.writerow(["source","target","prediction","reference"])
        w.writerows((a,b,pred[a,b],truth[a,b]) for a,b in sorted(pairs))
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

out=ROOT/"results"/args.task/args.method
out.mkdir(parents=True,exist_ok=True)
lock=(out/"run.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
model8=os.getenv("QWEN8","models/Qwen3-8B")
model30=os.getenv("QWEN30","models/Qwen3-30B-A3B-Instruct-2507")
started=time.monotonic()
with sqlite3.connect(out/"predictions.sqlite") as db:
    db.executescript(run.SCHEMA)
    sha=hashlib.sha256()
    for f in [Path(__file__),*(task/n for n in ("source.json","target.json","pairs.json","prune.py","coarse.py","refine.py","run.py"))]:
        sha.update(f.read_bytes())
    if args.method in ("B5","B6"):
        for name in ("retrieve.py","b6_definitions.py"):
            sha.update((ROOT/name).read_bytes())
        if args.stage=="retrieve":
            run.record_setting(db,"encoder",os.environ.get("EMBED_MODEL","sentence-transformers/multi-qa-mpnet-base-dot-v1"))
            if args.method=="B6": run.record_setting(db,"model8",model8)
    run.record_setting(db,"version",sha.hexdigest())
    if args.stage in ("prune","coarse"): run.record_setting(db,"model8",model8)
    if args.stage=="refine": run.record_setting(db,"model30",model30)
    if args.stage=="retrieve":
        from retrieve import retrieve
        db.execute("CREATE TABLE IF NOT EXISTS retrieval_done(ok INTEGER)")
        if not db.execute("SELECT ok FROM retrieval_done").fetchone():
            domain={"mini":"university course catalog","303304":"bibliographic ontology","g5":"grocery product"}[args.task]
            kept=retrieve(src,tgt,pairs,args.method,out,model8,domain)
            with db:
                db.executemany("INSERT INTO candidate VALUES(?,?,?)",((a,b,"") for a,b in kept))
                db.execute("INSERT INTO retrieval_done VALUES(1)")
    elif args.stage=="prune":
        import prune
        todo=sorted(branches-set(db.execute("SELECT a,b FROM root")))
        if todo: prune.load(model8,"cuda:0")
        for a,b in todo:
            start=time.monotonic()
            raw=prune.call_local_model(run.root_prompt(prune,src[a],tgt[b]))
            v=prune.parse_response(raw,src[a]["name"],tgt[b]["name"])
            with db: db.execute("INSERT INTO root VALUES(?,?,?,?,?,?,?)",(a,b,int(v["should_keep"]),v["confidence"],v["reason"],raw,time.monotonic()-start))
    elif args.stage=="coarse":
        import coarse
        coarse.LLM_CONFIG.update(model_path=model8,device="cuda:0")
        done={a for a, in db.execute("SELECT a FROM screened")}
        for i,(a,group) in enumerate(available(db).items(),1):
            if a in done: continue
            if group: coarse.load_llm_model()
            calls,seconds=coarse._LLM_CALL_COUNT,coarse._LLM_TOTAL_TIME
            matches,_,rows,fail=coarse.process_single_gpc(src[a],group,False,i)
            if [r["gb_id"] for r in rows]!=[b["id"] for b in group]: raise ValueError("Incomplete batch")
            with db:
                db.executemany("INSERT INTO coarse_output VALUES(?,?,?,?)",((a,r["gb_id"],r["relation"],r["reason"]) for r in rows))
                db.executemany("INSERT INTO candidate VALUES(?,?,?)",((a,r["gb_id"],r["relation"]) for r in matches))
                db.execute("INSERT INTO screened VALUES(?,?,?,?)",(a,len(rows),coarse._LLM_CALL_COUNT-calls,coarse._LLM_TOTAL_TIME-seconds))
    elif args.stage in ("refine","score"):
        if args.method=="M1":
            if dict(db.execute("SELECT a,count FROM screened"))!={a:len(v) for a,v in available(db).items()}: raise ValueError("Incomplete coarse stage")
        elif args.method in ("B5","B6"):
            if not db.execute("SELECT ok FROM retrieval_done").fetchone(): raise ValueError("Retrieval incomplete")
        elif args.stage=="refine":
            with db: db.executemany("INSERT OR IGNORE INTO candidate VALUES(?,?,?)",((a,b,"") for a,b in sorted(pairs)))
        elif set(db.execute("SELECT a,b FROM candidate"))!=pairs: raise ValueError("Incomplete B7")
        if args.stage=="refine":
            run.refine_stage(db,src,tgt,model30,"cuda:0")
        else: score(db)
if args.stage!="score":
    with (out/"stage_times.jsonl").open("a") as f:
        print(json.dumps({"stage":args.stage,"seconds":time.monotonic()-started}),file=f)
