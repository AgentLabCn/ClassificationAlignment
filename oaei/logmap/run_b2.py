import csv
import json
import os
import subprocess
import time
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parent / 'OAEI_three_tasks'
target = Path(os.environ.get('LOGMAP_HOME', Path.home()/'Desktop/baseline'))/'target'
classpath = os.pathsep.join([str(target/'logmap-matcher-4.0.jar'), str(target/'java-dependencies/*')])
summary = []
for task in ('mini','303304','g5'):
    inputs = root/'holdout/tasks'/task
    dest = out/'matching_only'/task
    dest.mkdir(parents=True,exist_ok=True)
    command = ['java','--add-opens','java.base/java.lang=ALL-UNNAMED','-cp',classpath,
               'uk.ac.ox.krr.logmap2.LogMap2_CommandLine','MATCHER',
               (inputs/'source.owl').as_uri(),(inputs/'target.owl').as_uri(),str(dest)+'/', 'false']
    start = time.monotonic()
    with (dest/'run.log').open('w') as log:
        subprocess.run(command,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
    elapsed = time.monotonic()-start
    mapped = {}
    for row in (dest/'logmap_mappings.txt').read_text().splitlines():
        a,b,rel,conf,typ = row.split('|')
        if typ=='CLS':
            mapped[a,b]=rel
    src,tgt=({r['id'] for r in json.loads((inputs/name).read_text())} for name in ('source.json','target.json'))
    assert all(a in src and b in tgt for a,b in mapped)
    for split in ('pilot','holdout'):
        truth=json.loads((root/split/'tasks'/task/'answers.json').read_text())
        hits=eq=eqhits=eqpred=0
        with (dest/(split+'.csv')).open('w') as f:
            w=csv.writer(f);w.writerow(['source','target','reference','prediction'])
            for a,b,r in truth:
                pred=mapped.get((a,b),'none')
                hits+=pred!='none';eq+=r=='=';eqpred+=pred=='=';eqhits+=pred==r=='='
                w.writerow([a,b,r,pred])
        summary.append(dict(task=task,split=split,count=len(truth),recovered=hits,eq_reference=eq,
                            eq_predicted=eqpred,eq_correct=eqhits,native_class_mappings=len(mapped),
                            native_relations=sorted(set(mapped.values())),seconds=round(elapsed,2)))
        print(summary[-1],flush=True)
(out/'summary.json').write_text(json.dumps(summary,indent=2))
