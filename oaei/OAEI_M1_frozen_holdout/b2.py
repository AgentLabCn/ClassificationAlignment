"""Run the supplied LogMap command on native ontologies, then score query coverage."""
import csv,json,os,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent
task=root/'tasks'/sys.argv[1]
home=Path(os.environ['LOGMAP_HOME']).resolve()
out=root/'results'/task.name/'B2'
out.mkdir(parents=True,exist_ok=True)
deps=next(d for d in (home/'target/java-dependencies',home/'target/lib') if list(d.glob('*.jar')))
start=time.monotonic()
subprocess.run(['java','--add-opens','java.base/java.lang=ALL-UNNAMED','-cp',str(home/'target/logmap-matcher-4.0.jar')+os.pathsep+str(deps/'*'),'uk.ac.ox.krr.logmap2.LogMap2_CommandLine','MATCHER',(task/'source.owl').as_uri(),(task/'target.owl').as_uri(),str(out)+'/', 'true'],cwd=home,check=True)
print('LogMap full ontology seconds:',time.monotonic()-start)
mapped=set()
for line in (out/'logmap_mappings.txt').read_text().splitlines():
    fields=line.split('|')
    if len(fields)>=5 and fields[4].strip().upper() in ('CLS','CLASSES','CLASS'):
        mapped.add(tuple(fields[:2]))
queries=json.loads((task/'pairs.json').read_text())
with (out/'predictions.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['source','target','prediction'])
    for a,b in queries: w.writerow([a,b,'related' if (a,b) in mapped else 'none'])
subprocess.run([sys.executable,str(root/'score_baseline.py'),task.name,str(out/'predictions.csv'),'--binary'],check=True)
