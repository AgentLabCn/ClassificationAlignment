"""Retrieve against the complete target vocabulary, then intersect the blind queries."""
import json
import os
import sqlite3
from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer

def texts(nodes, definitions=None):
    rows = []
    for node in nodes:
        parts = [node['name'], node.get('desc', '')]
        if definitions is not None:
            parts.append(definitions[node['id']])
        sep = ' ' if definitions is None else '. '
        rows.append(sep.join(x for x in parts if x))
    return rows

def get_definitions(nodes, out, model8, domain):
    import b6_definitions as gen
    from transformers import AutoTokenizer, AutoModelForCausalLM
    gen.domain = domain
    result = {}
    with sqlite3.connect(out/'definitions.sqlite') as db:
        db.execute('CREATE TABLE IF NOT EXISTS defs(id TEXT PRIMARY KEY, value TEXT)')
        result.update(db.execute('SELECT id,value FROM defs'))
        missing = [x for x in nodes if x['id'] not in result]
        if missing:
            gen.tokenizer = AutoTokenizer.from_pretrained(model8)
            gen.llm_model = AutoModelForCausalLM.from_pretrained(model8,torch_dtype=torch.bfloat16,device_map='cuda:0').eval()
            for node in missing:
                value = gen.gen_augmented_def(dict(node,description=node.get('desc','')))
                with db: db.execute('INSERT INTO defs VALUES(?,?)',(node['id'],value))
                result[node['id']] = value
            del gen.llm_model, gen.tokenizer
            torch.cuda.empty_cache()
    return result

def retrieve(src,tgt,pairs,method,out,model8,domain):
    ids = {a for a,b in pairs}
    source = [n for a,n in src.items() if a in ids]
    target = list(tgt.values())
    defs = get_definitions(source+target,out,model8,domain) if method=='B6' else None
    encoder = SentenceTransformer(os.environ.get('EMBED_MODEL','sentence-transformers/multi-qa-mpnet-base-dot-v1'),device='cuda:0')
    target_vectors = encoder.encode(texts(target,defs),convert_to_tensor=True,batch_size=64)
    found = set()
    for node,query in zip(source,texts(source,defs)):
        vec = encoder.encode(query,convert_to_tensor=True)
        scores = torch.cosine_similarity(vec,target_vectors,dim=-1)
        indices = set(torch.topk(scores,min(10,len(target))).indices.tolist())
        if method=='B6':
            indices.update(i for i,t in enumerate(target) if t['name'].strip()==node['name'].strip())
        found.update((node['id'],target[i]['id']) for i in indices)
    return sorted(found & pairs)
