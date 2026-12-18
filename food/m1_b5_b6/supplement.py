#!/usr/bin/env python3
"""Label-free evaluation-only control runs. No writes to full-run directories."""
import argparse, csv, fcntl, hashlib, json, os
from pathlib import Path
import run
from run import BASE, DATA, require
os.environ["HF_HUB_OFFLINE"]="1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('job',choices=['b5','direct'],nargs='?',default='b5')
    args=ap.parse_args()
    small=args.job=='b5'
    job='b5_8b' if small else 'direct_30b'
    run.check(DATA)
    path=BASE/'supplement_ids.json'
    pairs=[tuple(key) for key in run.load(path)]
    require(len(pairs)==len(set(pairs))==531 and len({a for a,b in pairs})==352,"评测 ID 数量异常")
    out=BASE/'runs'/('supplement_'+job)
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.chdir(out)
    cfg=dict(job=job,mode='evaluation_only',files={str(p.relative_to(BASE)):digest(p)
             for p in [Path(__file__).resolve(),BASE/'run.py',path,*DATA.glob('*.json'),*run.SRC.glob('*.py')]})
    settings=out/'settings.json'
    if settings.exists():
        require(run.load(settings)==cfg,'输入或脚本发生变化，不能续用旧缓存')
    else:
        require(not (out/'pairs.sqlite').exists(), '缺少缓存配置')
        run.dump(settings,cfg)
    verified=out/'verified.json'
    if verified.exists():
        v=run.load(verified)
        require(v['settings']==cfg and all(digest(out/f)==s for f,s in v['outputs'].items()),'已完成文件发生变化')
        print('已完成',out)
        return
    import torch, meter, judge
    require(torch.cuda.is_available() and torch.cuda.device_count()==1, "请指定一张 GPU")
    meter.stage="pairs"
    a,b=[run.load(DATA/f) for f in ('GPC.json','GB.json')]
    left={x['id']:x for x in a}
    right={x['id']:x for x in b}
    require(all(x in left and y in right for x,y in pairs),"存在未知 ID")
    if small:
        import b5
        sources={x for x,y in pairs}
        pool=b5.load_class_json(DATA/'GB.json')
        b5.load_embed_model()
        emb=b5.embed_model.encode([x["raw_text"] for x in pool], convert_to_tensor=True,
                                  batch_size=64, show_progress_bar=True)
        candidates={5:set(),10:set()}
        for row in b5.load_class_json(DATA/'GPC.json'):
            if row['id'] not in sources:
                continue
            query=b5.embed_model.encode(row['raw_text'],convert_to_tensor=True)
            sims=torch.cosine_similarity(query,emb,dim=-1)
            for k in candidates:
                idx=torch.topk(sims,k=k).indices.tolist()
                candidates[k].update((row['id'],pool[n]['id']) for n in idx)
        for k,cand in candidates.items():
            require(len(cand)==len(sources)*k,"候选数异常")
        groups={f'b5_k{k}_8b':s & set(pairs) for k,s in candidates.items()}
        del emb, query, sims
        b5.embed_model=None
        torch.cuda.empty_cache()
    else:
        groups={'direct_30b':set(pairs)}
    snapshot={key:[list(p) for p in sorted(value)] for key,value in groups.items()}
    snap=out/'selected.json'
    if snap.exists():
        require(run.load(snap)==snapshot,'检索发生变化，不能沿用断点')
    else:
        run.dump(snap,snapshot)
    selected=sorted(set().union(*groups.values()))
    require(bool(selected), "未命中任何评测对，请检查输入")
    valid={}
    for key in selected:
        rel=meter.fetch(key)
        if rel in run.REL:
            valid[key]=rel
    print("候选命中", {k:len(v) for k,v in groups.items()},"去重后",len(selected),"已完成",len(valid),flush=True)
    if len(valid)<len(selected):
        model,tok=judge.load(judge.SMALL if small else judge.MODEL,accelerated=not small)
        for i,key in enumerate(selected,1):
            if key in valid:
                continue
            x,y=key
            r=judge.decide(model,tok,left[x],right[y],small=small)
            if r.relation in run.REL:
                valid[key]=r.relation
                meter.store(key,r.relation)
            print(f"{i}/{len(selected)} 已成功 {len(valid)}",flush=True)
    require(len(valid)==len(selected),"有未成功的判定，请核对 judge_failures.jsonl，未计为无关联")
    outputs={}
    for name,keys in groups.items():
        dest=out/(name+'.csv')
        tmp=dest.with_suffix('.tmp')
        with tmp.open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.writer(f)
            writer.writerow(['gpc_id','gb_id','relation','selected'])
            for key in pairs:
                writer.writerow([*key,run.REL[valid[key]] if key in keys else '无关联',int(key in keys)])
        tmp.replace(dest)
        outputs[dest.name]=digest(dest)
    run.dump(verified,dict(settings=cfg,outputs=outputs,selected_unique=len(selected),n=len(pairs)))
    print('评测集补跑完成',out)


if __name__=="__main__":
    main()
