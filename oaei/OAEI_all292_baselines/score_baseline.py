"""Score a baseline export after aligning source and target URI direction."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('task',choices=['mini','303304','g5'])
p.add_argument('csv_file',type=Path)
p.add_argument('--binary',action='store_true',help='score retrieval coverage only')
args=p.parse_args()
base=Path(__file__).resolve().parent/'tasks'/args.task
truth={(a,b):r for a,b,r in json.loads((base/'answers.json').read_text())}
pred={}
with args.csv_file.open(encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        key=row['source'],row['target']
        value=row['prediction'].strip()
        if key not in truth or key in pred or value not in {'=','>','<','none'}|({'related'} if args.binary else set()):
            raise ValueError(f'Invalid row {row}')
        pred[key]=value
if pred.keys()!=truth.keys():
    raise ValueError('Supply one row per query, including none for a rejected query.')
report={'total':len(truth),'returned_mapping':sum(v!='none' for v in pred.values())}
report['coverage']=report['returned_mapping']/len(truth)
if not args.binary:
    by={}
    for rel in '=><':
        hit=sum(truth[k]==pred[k]==rel for k in truth)
        n=sum(r==rel for r in truth.values())
        m=sum(r==rel for r in pred.values())
        by[rel]=dict(correct=hit,reference=n,predicted=m,precision=hit/m if m else 0,recall=hit/n,F1=2*hit/(m+n))
    report.update(by_relation=by,typed_accuracy=sum(pred[k]==truth[k] for k in truth)/len(truth),macro_F1=sum(x['F1'] for x in by.values())/3)
print(json.dumps(report,indent=2))
