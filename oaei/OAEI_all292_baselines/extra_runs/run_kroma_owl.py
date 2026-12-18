import csv, hashlib, json, os, sqlite3, sys, time
from pathlib import Path
here=Path(__file__).resolve().parent
# kroma_release/ = a local checkout of the KROMA 0.3.1 source (the official
# release package), placed next to this script. It is distributed separately
# under its own license; see the repository README for details.
sys.path.insert(0,str(here/"kroma_release"))
import kroma
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
model_path="models/Qwen3-30B-A3B-Instruct-2507"
start=time.monotonic()
tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,torch_dtype=torch.bfloat16,device_map="cuda:0").eval()
load_seconds=time.monotonic()-start
print("KROMA 0.3.1 OWL matcher, local 30B ready",flush=True)
class Judge:
    def generate(self,system,user,**kwargs):
        key=hashlib.sha256(json.dumps([system,user,model_path],ensure_ascii=False).encode()).hexdigest()
        row=db.execute("SELECT reply,n_in,n_out FROM calls WHERE key=?",(key,)).fetchone()
        if row: return row
        prompt=tokenizer.apply_chat_template([dict(role="system",content=system),dict(role="user",content=user)],tokenize=False,add_generation_prompt=True)
        inputs=tokenizer(prompt,return_tensors="pt").to(model.device)
        n=inputs.input_ids.shape[1]
        t=time.monotonic()
        with torch.inference_mode():
            pred=model.generate(**inputs,do_sample=False,max_new_tokens=256)
        ids=pred[0,n:]
        resp=tokenizer.decode(ids,skip_special_tokens=True)
        db.execute("INSERT INTO calls VALUES(?,?,?,?,?)",(key,resp,n,len(ids),time.monotonic()-t))
        db.commit()
        return resp,n,len(ids)
for task in ["mini","303304","g5"]:
    out=here/"kroma_owl"/task
    out.mkdir(parents=True,exist_ok=True)
    if (out/"metrics.json").exists(): continue
    db=sqlite3.connect(out/"calls.sqlite",check_same_thread=False)
    db.execute("CREATE TABLE IF NOT EXISTS calls(key TEXT PRIMARY KEY,reply TEXT,n_in INT,n_out INT,seconds REAL)")
    owls=here.parent/"bertmap_retry" if task=="g5" else here.parent/"tasks"/task
    start=time.monotonic()
    print("starting",task,flush=True)
    result=kroma.match(str(owls/"source.owl"),str(owls/"target.owl"),llm=Judge(),workers=1)
    result.save(out/"alignments.csv")
    stats=dict(task=task,matches=len(result),llm_calls=result.llm_calls,exact_matches=result.exact_matches,input_tokens=result.input_tokens,output_tokens=result.output_tokens,wall_seconds=time.monotonic()-start,shared_model_load_seconds=load_seconds,peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (out/"metrics.json").write_text(json.dumps(stats))
    db.close()
    print(stats,flush=True)
