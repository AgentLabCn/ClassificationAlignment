import csv, json
from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parent
frozen=base.parent/"OAEI_M1_frozen_holdout"
rows=[]
for task in ("mini","303304","g5"):
    gold={(a,b):r for a,b,r in json.loads((frozen/"tasks"/task/"answers.json").read_text())}
    eq={p for p,r in gold.items() if r=="="}
    for method in ("BERTMap","KROMA-OWL","BERTSubs","M1","B5","B6","B7"):
        path={"BERTMap":base/"bertmap_retry"/"results"/task/"bertmap/match/repaired_mappings.tsv","KROMA-OWL":here/"kroma_owl"/task/"alignments.csv","BERTSubs":here/"subs"/task/"predictions.csv","M1":frozen/"results"/task/"M1/predictions.csv"}.get(method,base/"results"/task/method/"predictions.csv")
        if not path.is_file(): continue
        with path.open() as f:
            records=list(csv.DictReader(f,delimiter="\t" if method=="BERTMap" else ","))
        if method=="BERTMap":
            pred={(row["SrcEntity"],row["TgtEntity"]):"=" for row in records}
        elif method=="KROMA-OWL":
            pred={(row["source"],row["target"]):row["relation"] for row in records}
        else:
            pred={(row["source"],row["target"]):row["prediction"] for row in records}
            assert gold.keys()<=pred.keys(),(task,method)
        ep={p for p in gold if pred.get(p)=="="}
        hits=len(ep&eq)
        exact=sum(pred.get(p)==r for p,r in gold.items() if r in "<>")
        row=dict(task=task,method=method,n=len(gold),recovered=sum(pred.get(p) in ("=","<",">") for p in gold),eq_pred=len(ep),eq_true=len(eq),eq_hit=hits,eq_f1=round(2*hits/(len(ep)+len(eq)),4),direction_correct=exact,direction_total=len(gold)-len(eq))
        if method=="BERTSubs":
            for k in ["recovered","eq_pred","eq_hit","eq_f1"]: row[k]=""
        if method in ("BERTMap","KROMA-OWL"): row["direction_correct"]=""
        rows.append(row)
with open(here/"quality.csv","w") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
