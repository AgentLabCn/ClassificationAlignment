#!/usr/bin/env python3
"""Compare sampled generation with and without the local MoE iterator change."""
import argparse, hashlib, time, json, os
import run
from run import BASE, DATA, require
os.environ["HF_HUB_OFFLINE"] = "1"


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pairs',type=int,default=3)
    args=ap.parse_args()
    a,b=run.check(DATA)
    require(1<=args.pairs<=len(b),"请指定 1 至 357 对")
    import torch, judge, fast_route, check_moe
    require(torch.cuda.is_available() and torch.cuda.device_count()==1, "请选择单卡")
    require(torch.cuda.mem_get_info(0)[0]>68*2**30, "空闲显存不足 68 GiB")
    model,tok=judge.load(accelerated=False)
    layers,orig,fast=fast_route.routing(model)
    out=BASE/'checks'
    out.mkdir(exist_ok=True)
    target=out/f"sample_{time.time_ns()}.jsonl"
    print("验证记录",target,flush=True)
    elapsed=[0.,0.]
    for i in range(args.pairs):
        x=a[i*len(a)//args.pairs]
        y=next(t for t in b if t["id"]=="N_level1_31") if i==0 else b[(30+i*len(b)//args.pairs)%len(b)]
        results=[]
        for j in (i%2,1-i%2):
            tag=['original','active'][j]
            print(i+1,x['id'],y['id'],tag,"开始",flush=True)
            trace=[]
            with check_moe.use(layers,[orig,fast][j]):
                torch.cuda.synchronize()
                start=time.monotonic()
                r=judge.decide(model,tok,x,y,trace=trace,fail_log=None)
                torch.cuda.synchronize()
                dt=time.monotonic()-start
            elapsed[j]+=dt
            results.append((trace,r.relation,r.decision))
            row=dict(index=i+1,source=x['id'],target=y['id'],mode=tag,seconds=round(dt,3),
                     tokens=sum(len(t)-off for _,off,t in trace),relation=r.relation,
                     token_trace_sha256=hashlib.sha256(json.dumps(trace).encode()).hexdigest())
            with target.open("a",encoding="utf-8") as f:
                print(json.dumps(row,ensure_ascii=False),file=f)
            print(row,flush=True)
            require(r.relation!="PARSE_FAIL" and trace and len(trace)==r.calls==r.retry_used+1,
                    "样本生成异常或解析失败，请检查日志")
        require(results[0]==results[1],"输入、生成序列、重试或判定不同，暂停切换")
    print(f"PASS 采样模式 {args.pairs} 对一致。实测总耗时比 {elapsed[0]/elapsed[1]:.2f}x，仅限这些样本。")


if __name__=="__main__":
    main()
