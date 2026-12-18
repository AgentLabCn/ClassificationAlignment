#!/usr/bin/env python3
"""One isolated job per invocation. Use check before inference. Never reads reference labels."""
import argparse, csv, datetime, hashlib, json, os, shutil, subprocess, sys, time
from collections import Counter
from pathlib import Path
BASE = Path(__file__).resolve().parent
SRC = BASE / 'src'
sys.path.insert(0, str(SRC))
import coarse

DATA = BASE/'data'
SERVER = Path('./experiment_inputs')
JOBS={'b5':'topk10_30b','b6':'topk10_8b'}
COARSE = 'Food_GB_Qwen_coarse-grained_results.csv'
REFINE = '单阶段精筛结果_全量.csv'
REL = {'无':'无关联','等价':'等价','包含':'包含','被包含':'被包含'}
EN = {'Equivalent':'等价','Superordinate':'包含','Subordinate':'被包含','Unrelated':'无关联'}

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def dump(path,obj):
    path=Path(path)
    tmp=path.with_name(path.name+'.writing')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding='utf-8')
    tmp.replace(path)

def canonical(items):
    fields=[[x['id'],x.get('parent_id'),x['name'],x['path'],x.get('description') or '',x.get('parent_name') or ''] for x in items]
    return hashlib.sha256(json.dumps(fields,ensure_ascii=False).encode()).hexdigest()

def check(data):
    a,b=[load(data/(x+'.json')) for x in ('GPC','GB')]
    ar={x['id']for x in a}
    br={x['id'] for x in b}
    print('GPC / GB',len(ar),len(br),'跨体系重号',len(ar&br))
    require([canonical(a),canonical(b)]==['1e3dd6a4d59f7f1051d50d001ffe696f21d92017171192bc230cd0af5f2e4c2b', '4532e61344dc85a185be3a602137238d20e99e3a26dbedb02715562a22b8e624'],'请核对树的版本、ID、顺序、名称、父链、路径及描述')
    print('数据核验通过。三组均用全量 1055 个源类别和 357 个目标类别。')
    ra,rb=coarse.build_root_map(a,"GPC"),coarse.build_root_map(b,"GB")
    print('一级根对',len(set(ra.values())), '×',len(set(rb.values())), '  全量类别对',len(a)*len(b))
    for idx in ('N_level1_884','N_level1_988'):
        print(idx, '本体系子树节点数（含根）',list(ra.values()).count(idx))
    return a,b

def lines(path):
    with open(path,encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def rows(path):
    with open(path,encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def save_map(d, mapping, filename='predictions.csv'):
    with (d/filename).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['gpc_id','gb_id','relation'])
        for (i,j),r in mapping.items():
            w.writerow([i,j,r])

_lock_fds=()

def command(d,stage,*args):
    completed=d/(stage+'.accepted.json')
    if completed.exists():
        return load(completed)
    count=1+len(list(d.glob(stage+'.*.log')))
    prefix=stage+'.'+str(count)
    logfile=d/(prefix+'.log')
    print('启动',stage,'日志',logfile,flush=True)
    env=dict(os.environ, JDIS_STAGE=stage, HF_HUB_OFFLINE="1")
    raw=d/(stage+'.meter.json')
    if raw.exists():
        raw.rename(d/(prefix+'.previous.json'))
    start=time.monotonic()
    with logfile.open('x',encoding='utf8')as log:
        import signal
        proc=subprocess.Popen([sys.executable,'-u',stage+'.py',*args],cwd=d,env=env,
            stdout=log,stderr=subprocess.STDOUT,pass_fds=_lock_fds)
        old=signal.signal(signal.SIGTERM, lambda sig, frame: proc.terminate())
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.send_signal(signal.SIGINT)
            proc.wait()
            raise
        finally:
            signal.signal(signal.SIGTERM,old)
    elapsed=time.monotonic()-start
    try:
        record=load(raw) if raw.exists() else {}
    except ValueError:
        record={}
    record.update(process_seconds=elapsed,returncode=proc.returncode)
    dump(d/(prefix+'.stats.json'),record)
    require(proc.returncode==0,'运行中断或未完成，请查看 '+str(logfile))
    require('peak_allocated_GiB' in record,'本次未记录显存峰值，请检查日志')
    sessions=[load(f)for f in d.glob(stage+'.*.stats.json')]
    return dict(stage=stage,generate_attempts=sum(m.get('generate_attempts',0)for m in sessions),
        sessions=count,process_seconds=sum(m['process_seconds']for m in sessions),
        peak_allocated_GiB=max(m.get('peak_allocated_GiB',0)for m in sessions),gpu=record['gpu'],
        partial_cost=(count!=len(sessions) or any('generate_attempts' not in m for m in sessions)))

def baseline(d,job,a,b,report):
    method,cfg=job[:2],JOBS[job]
    k=int(cfg.split('_')[0][4:])
    ids={x['id'] for x in a}
    gb={x['id']for x in b}
    os.environ['JDIS_CONFIG']=cfg
    met=command(d,method,*(['--config',cfg] if method=='b6' else []))
    report['stages']=[met]
    pred={}
    if method=='b6':
        cost=load(d/f'genom_cost_stats_{cfg}.json')
        defs={r['id'] for r in lines(next(d.glob('genom_def_cache_*.jsonl')))}
        require(defs=={'GPC::'+i for i in ids}|{'GB::'+j for j in gb},'定义缓存不完整')
        cand=load(d/'candidates.json')
        expected={(i,j)for i,l in cand.items()for j in l}
        for r in lines(d/f'genom_cache_{cfg}.jsonl'):
            if r['rel'] in EN:
                pred[r['a_id'],r['b_id']]=EN[r['rel']]
        raw=load(d/f'genom_pred_raw_{cfg}.json')
        require({(r['a_id'],r['b_id']):EN[r['relation']] for r in raw}=={key:v for key,v in pred.items()if v!='无关联'},'有效映射与判定缓存不符')
        require(set(pred)==expected and len(pred)==cost['total_candidate_pairs'] and cost['unresolved_candidate_pairs']==0,'候选集合或判定覆盖异常')
        if met['sessions']==1: require(cost['gen_invocation']>=len(defs) and cost['judge_invocation']+len(defs)==met['generate_attempts'],'生成或判定调用数不符')
        report.update(generated_definitions=len(defs),extra_candidates=len(pred)-k*len(ids),judgment_attempts=cost['judge_invocation'],parse_fail_attempts=cost['llm_parse_fail_invocations'])
    else:
        cost=load(d/f'llms4om_cost_stats_{cfg}.json')
        cache={(r['gpc_id'],r['gb_id']):r['rel'] for r in lines(d/f'llms4om_cache_{cfg}.jsonl')}
        for r in load(d/f'llms4om_result_{cfg}.json'):
            p=(r['gpc_id'],r['gb_id'])
            require(r['predict_relation'] in REL and cache.get(p)==r['predict_relation'] and p not in pred,'B5 解析失败、缓存不符或重复 '+str(p))
            pred[p]=REL[r['predict_relation']]
        require(len(pred)==k*len(ids) and (met['sessions']>1 or len(pred)<=met['generate_attempts']),'B5 对数或调用异常')
        report.update(parse_fail_attempts=cost['llm_parse_fail_invocations_this_run'])
    cnt=Counter(i for i,j in pred)
    require(cost['completed'] and set(cnt)==ids and min(cnt.values())>=k and all(j in gb for i,j in pred),'配置未完成或来源 ID 不全')
    report.update(sources=len(ids),candidates=len(pred),related=sum(v!='无关联' for v in pred.values()))
    save_map(d,pred)

def prepare(d,a,b,roots):
    require(len(roots)==384,'根对数量不完整')
    for r in roots:
        require(r.get("parsed_ok") is True and isinstance(r['has_mapping'],bool) and 0<=r['confidence']<=100,'根判断解析异常，核查 roots80.json')
        require(r['should_keep']==(r['has_mapping'] or r['confidence']<80),'根判断与 80 档不一致')
    dump(d/'roots_used.json',roots)
    dump(d/'root_ids.json',[coarse.build_root_map(items) for items in (a,b)])
    pools=coarse.prepare_candidates(a,b,d/'roots_used.json')
    expected={(x["id"],y["id"]) for x in a for y in pools[x["root_id"]]}
    require(len(expected)==len(a)*len(b)-sum(r["cut_pairs"] for r in roots),"根对乘积与实际枚举不一致")
    batches=sum((len(pools[x['root_id']])+49)//50 for x in a)
    return expected,batches

def relation(row,prefix=''):
    v=row[prefix+'relation']
    require(v in REL and row[prefix+'decision']==('否' if v=='无' else '是'),'判定与关系不一致或未成功解析，请先复核 '+str((row['gpc_id'],row['gb_id'])))
    return REL[v]

def pipeline(d,a,b,report):
    start=time.monotonic()
    stages=report['stages']
    stages.append(command(d,'root'))
    if stages[0]['sessions']==1:
        require(stages[0]['generate_attempts']>=384,'根判断调用不完整')
    roots=load(d/'roots80.json')
    expected,batches=prepare(d,a,b,roots)
    dump(d/'root.accepted.json',stages[0])
    report['retained_by_root']=len(expected)
    report['retained_root_pairs']=sum(r['should_keep']for r in roots)
    stages.append(command(d,'coarse','--prune','roots_used.json'))
    report['through_coarse_minutes']=(time.monotonic()-start)/60
    decisions={}
    for row in rows(d/COARSE):
        key=(row['gpc_id'],row['gb_id'])
        require(key not in decisions and row['parse_fail']=='False','粗筛有重复或未解决的解析失败 '+str(key))
        decisions[key]=relation(row)
    require(set(decisions)==expected,'粗筛输入与输出的 ID 对不符')
    dump(d/'coarse.accepted.json',stages[-1])
    report.update(coarse_rows=len(decisions),coarse_batches=batches,coarse_extra_calls=stages[-1]['generate_attempts']-batches)
    save_map(d,decisions,'coarse_predictions.csv')
    fine={k for k,v in decisions.items() if v!='无关联'}
    require(fine,'未产生可精筛项，请核实输入')
    # 直接按 ID 回填两侧属性，精筛输入不写入任何预测、批次标识或参考标签。
    amap,bmap=[{x['id']:x for x in nodes} for nodes in (a,b)]
    with (d/'refine_input.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f)
        w.writerow(['GPC分类体系类别名','GB分类体系类别名','GPC路径','GB路径','GPC描述','GB描述','gpc_id','gb_id'])
        for i,j in sorted(fine):
            x,y=amap[i],bmap[j]
            w.writerow([x['name'],y['name'],x['path'],y['path'],x.get('description') or '',y.get('description') or '',i,j])
    inputs=[(x['gpc_id'],x['gb_id'])for x in rows(d/'refine_input.csv')]
    require(len(inputs)==len(fine) and set(inputs)==fine,'精筛输入与应传入的 ID 对不符')
    stages.append(command(d,'refine'))
    pred={}
    for row in rows(d/REFINE):
        key=(row['gpc_id'],row['gb_id'])
        require(key not in pred and row['status']=='ok','精筛未完成或重复 '+str(key))
        pred[key]=relation(row,'refine_')
    require(set(pred)==fine,'精筛输出覆盖不完整')
    report.update(refine_rows=len(fine),related=sum(v!='无关联'for v in pred.values()),refine_extra_calls=stages[-1]['generate_attempts']-len(fine))
    save_map(d,pred)

def main():
    import fcntl
    parser=argparse.ArgumentParser()
    parser.add_argument('job',choices=['check','b5','b6','m1'])
    parser.add_argument('--data',type=Path,default=DATA,help='仅供 check 比对本地树')
    parser.add_argument('--resume',type=Path,help='同一运行器创建的未完成目录')
    parser.add_argument('--batch',help='固定运行批次，存在时自动续跑')
    parser.add_argument('--reuse-m1',type=Path, help='仅读取已完成并校验的 M1 剪枝和粗筛阶段')
    args=parser.parse_args()
    require(args.reuse_m1 is None or args.job=='m1','--reuse-m1 仅限 M1')
    if args.batch is not None:
        import re
        require(not args.resume and re.fullmatch('[a-zA-Z0-9_-]{1,64}', args.batch), '批次名不合法或与 --resume 冲突')
    require(args.data==DATA or args.job=='check','正式任务使用原配置数据路径')
    a,b=check(args.data)
    if args.job=='check':
        return
    job=args.job
    require(len([v for v in os.getenv('CUDA_VISIBLE_DEVICES','').split(',') if v.strip()])==1,'请指定一张可用 GPU')
    files=[Path(__file__),*SRC.glob('*.py')]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    data_hashes={k:sha(DATA/k) for k in ('GPC.json','GB.json')}
    config=dict(job=job,mode='full',data_hashes=data_hashes,inputs=[canonical(a),canonical(b)],scripts={p.name:sha(p)for p in files})
    global _lock_fds
    runs=BASE/'runs'
    runs.mkdir(exist_ok=True)
    if args.resume:
        d=args.resume.resolve()
        require(d.parent==runs.resolve() and (d/'settings.json').exists(),'只能续跑本包内已初始化的目录')
    else:
        suffix=args.batch or datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        d=runs/(job+'_'+suffix)
        d.mkdir(exist_ok=bool(args.batch))
    lock=(d/'.job.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    _lock_fds=(lock.fileno(),)
    resumed=(d/'settings.json').exists()
    if resumed:
        require(load(d/'settings.json')==config and all(sha(d/p.name)==sha(p)for p in files),'代码或输入变化，不能沿用缓存')
    else:
        require(not any(d.glob('*.log')) and not any(d.glob('*.sqlite')) and not any(d.glob('*.jsonl')), '缺少运行配置，停止复用')
        for path in files:shutil.copy2(path,d/path.name)
        (d/'data').mkdir(exist_ok=True)
        for k in data_hashes:shutil.copy2(DATA/k,d/'data'/k)
        dump(d/'settings.json',config)
    require(all(sha(d/'data'/k)==value for k,value in data_hashes.items()),"本轮分类树与来源不一致")
    if (d/'verified.json').exists():
        previous=load(d/'verified.json')
        require(previous['job']==job and previous['score_files'] and all(sha(d/k)==v for k,v in previous['score_files'].items()),'已完成结果校验失败')
        print('已完成，跳过', d,flush=True)
        return
    print('断点恢复' if resumed else '全新运行',job,'GPU',os.environ['CUDA_VISIBLE_DEVICES'],flush=True)
    print('本次目录',d,flush=True)
    models=[SERVER/'Qwen3-8B', SERVER.parent/'models/Qwen/Qwen3-30B-A3B-Instruct-2507', SERVER.parent/'.cache/huggingface/hub/models--BAAI--bge-large-zh-v1.5/snapshots/79e7739b6ab944e86d6171e44d24c997fc1e0116']
    for path in (models[:2] if job=='m1' else models[1:] if job=='b5' else models):
        require(path.is_dir(),'模型目录不存在 '+str(path))
    preflight='import torch, transformers, pandas, tqdm, accelerate; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.cuda.get_device_name(0))'
    if job!='m1':preflight+='; import sentence_transformers'
    subprocess.run([sys.executable,'-c',preflight],check=True)
    reuse=d/'imported_8b.json'
    if args.reuse_m1:
        old=args.reuse_m1.resolve()
        require(old!=d.resolve(),'需指定原版 M1 目录')
        if reuse.exists():
            require(load(reuse)['source']==str(old),'原始 8B 目录发生变化')
        else:
            require(not any(d.glob('*.log')) and not any(d.glob('*.sqlite')),'当前目录已进行过其他计算，请换新批次')
            source=load(old/'settings.json')
            require(source['job']=='m1' and source['data_hashes']==data_hashes and source['inputs']==config['inputs'],'分类树或实验不匹配')
            for module in ('root.py','coarse.py','meter.py'):
                require(sha(old/module)==config['scripts'][module]==source['scripts'][module],'8B 阶段代码不一致')
            names=['roots80.json',COARSE,'root.accepted.json','coarse.accepted.json']
            require(all((old/k).is_file() for k in names),'旧版 8B 两阶段尚未完成校验，请等到 coarse.accepted.json 出现后重试')
            for stage in ['root','coarse']:
                require(load(old/(stage+'.accepted.json'))['stage']==stage, '阶段记录不符')
            checks={k:sha(old/k) for k in names}
            for k in names:
                part=d/(k+'.copying')
                shutil.copyfile(old/k,part)
                require(sha(part)==checks[k]==sha(old/k),'上游输出变化，请稍后再试')
            dump(d/'import.pending',dict(source=str(old),files=checks))
            for k in names:
                (d/(k+'.copying')).replace(d/k)
            (d/'import.pending').replace(reuse)
    require(not (d/'import.pending').exists(), '导入未完成，请带上相同的 --reuse-m1 参数重试')
    report=dict(config,final_judge=dict(model="Qwen3-30B-A3B-Instruct-2507",dtype="bfloat16",do_sample=True, temperature=0.2, top_p=0.9, max_new_tokens=1800, repetition_penalty=1.05, retries=2, base_seed=42, seed_by="gpc_id|gb_id|attempt"),stages=[],visible_gpu=os.environ['CUDA_VISIBLE_DEVICES'],routing_30b='active_single_token')
    if reuse.exists():
        provenance=load(reuse)
        require(all(sha(d/k)==v for k,v in provenance['files'].items()),'导入的 8B 阶段内容发生变化')
        report['imported_8b']=provenance
        print('使用已校验的剪枝与粗筛输出，重新核对覆盖范围，30B 仅使用独立目录的断点',flush=True)
    begin=time.monotonic()
    if job=='m1':pipeline(d,a,b,report)
    else:baseline(d,job,a,b,report)
    report.update(last_session_wall_minutes=(time.monotonic()-begin)/60,
        attempts=sum(t['generate_attempts']for t in report['stages']),
        process_minutes=sum(t['process_seconds']for t in report['stages'])/60,
        peak_allocated_GiB=max(t['peak_allocated_GiB']for t in report['stages']),
        uninterrupted=(not reuse.exists() and not resumed and all(t['sessions']==1 and not t['partial_cost']for t in report['stages'])))
    if reuse.exists():
        report['through_coarse_minutes']=sum(m['process_seconds'] for m in report['stages'][:2])/60
        report['timing_note']='Includes original 8B stage records. Do not report as an uninterrupted end-to-end measurement.'
    required=['predictions.csv']
    if job=='m1':required+=['coarse_predictions.csv','roots_used.json','root_ids.json']
    report['score_files']={k:sha(d/k) for k in required}
    dump(d/'verified.tmp',report)
    (d/'verified.tmp').replace(d/'verified.json')
    print('结果覆盖核验完成',d/'verified.json',flush=True)
if __name__=='__main__':main()
