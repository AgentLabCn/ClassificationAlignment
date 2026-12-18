#!/usr/bin/env python3
"""Offline scoring only. Run with a verified folder copied from the server."""
import csv,sys,json,math
from collections import Counter
from pathlib import Path
BASE=Path(__file__).resolve().parent
TYPES=['等价','包含','被包含','无关联']
NEG=TYPES[-1]
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
def tab(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def key(r):
    return r['gpc_id'],r['gb_id']
def ratio(x,y):
    return x/y if y else 0.
def prf(a,b,c):
    return dict(precision_percent=100*ratio(a,a+b),recall_percent=100*ratio(a,a+c),F1=ratio(2*a,2*a+b+c))
def metrics(y):
    cm=Counter(y)
    mat=[[cm[i,j]for j in TYPES]for i in TYPES]
    scores={}
    for i in TYPES:
        tp=cm[i,i]
        scores[i]=prf(tp,sum(cm[j,i]for j in TYPES if i!=j),sum(cm[i,j]for j in TYPES if i!=j))
    tp=sum(i!=NEG and j!=NEG for i,j in y)
    tn=cm[NEG,NEG]
    fp=sum(i==NEG and j!=NEG for i,j in y)
    fn=sum(i!=NEG and j==NEG for i,j in y)
    return dict(n=len(y),binary=dict(TP=tp,FP=fp,FN=fn,TN=tn,**prf(tp,fp,fn)),RTA_percent=100*sum(cm[i,i]for i in TYPES)/len(y),macro_F1=sum(t['F1']for t in scores.values())/4,classes=scores,order=TYPES,matrix_true_rows=mat)
def comparison(d,out):
    old=read(BASE/'paper.json')[out['job']]
    new=out['final']
    with (d/'论文指标对照.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f)
        w.writerow(['方法','位置','评测集','指标','原稿基准','本次复算','展示值是否改变'])
        def emit(where,dataset,metric,x,y,n):
            a=f"{x:.{n}f}"
            b=f"{y:.{n}f}"
            w.writerow([out['job'].upper(),where,{'gold':'Gold Standard Dataset','extended':'Extended Dataset','Prior':'Prior Reference Dataset'}[dataset],metric,a,b,'变动' if a!=b else '相同'])
        emit('Table 8','Prior','RRA (%)',old['hit']/296*100,new['prior_RRA_percent'],2)
        for ds in ('gold','extended'):
            a,b=old[ds],new[ds]
            emit('Figure 4',ds,'RTA (%)',a['acc'],b['RTA_percent'],2)
            emit('Figure 4',ds,'Macro-F1',a['mf'],b['macro_F1'],2)
            emit('详细值',ds,'Macro-F1',a['mf'],b['macro_F1'],4)
            for j,name in enumerate(['precision_percent','recall_percent','F1']):
                n=[2,2,4][j]
                emit('Table 9',ds,name,a['bin'][j],b['binary'][name],n)
                for i,t in enumerate(TYPES):
                    emit('Table 10',ds,t+' '+name,a['cls'][3*i+j],b['classes'][t][name],n)
            if out['job']=='m1' and ds=='extended':
                for i,row in enumerate(TYPES):
                    for j,col in enumerate(TYPES):
                        emit('Table 15',ds,row+' → '+col,a['matrix'][i][j],b['matrix_true_rows'][i][j],0)

def score(d):
    info=read(d/'verified.json')
    if info['mode']!='full' or info['job'] not in ('b5','b6','m1'):raise ValueError('请提供三种主配置的完整目录')
    import hashlib
    required={'predictions.csv'}
    if info['job']=='m1':required.update(['coarse_predictions.csv','roots_used.json','root_ids.json'])
    for name in required:
        if info['score_files'][name]!=hashlib.sha256((d/name).read_bytes()).hexdigest():
            raise ValueError('评分输入不属于本次完成的运行，或被重新保存过 '+name)
    # Reference labels are loaded from the public benchmark CSVs:
    # prior_reference.csv (296 'prior' rows) + extended.csv (300 rows; the 100
    # 'gold+extended' rows are the expert-adjudicated gold standard subset).
    root=BASE.parent.parent
    rows=tab(root/'data/food/prior_reference.csv')+tab(root/'data/food/extended.csv')
    p={key(r)for r in rows if r['dataset']=='prior'}
    e=[r for r in rows if 'extended' in r['dataset']]
    g=[r for r in e if 'gold' in r['dataset']]
    limited=False
    if (len(p),len(e),len(g))!=(296,300,100):raise ValueError('参考文件数量异常')
    out={'job':info['job'],'mode':info['mode']}
    def calculate(file,note):
        pairs=tab(d/file)
        pred={key(r):r['relation']for r in pairs}
        if len(pred)!=len(pairs) or set(pred.values())-set(TYPES):raise ValueError('预测重复或存在非法标签')
        if len(pred)!=info.get('coarse_rows' if note=='without_refinement' else 'refine_rows',info.get('candidates')):raise ValueError('提交的 CSV 与 verified.json 对数不符')
        hit=sum(pred.get(x,NEG)!=NEG for x in p)
        result={'prior_hit':hit,'prior_RRA_percent':100*hit/len(p),'predicted_distribution':dict(Counter(pred.values()))}
        result['gold']=metrics([(r['label'],pred.get(key(r),NEG))for r in g])
        if not limited:
            result['extended']=metrics([(r['label'],pred.get(key(r),NEG))for r in e])
        with (d/(note+'_evaluation.csv')).open('w',encoding='utf-8-sig',newline='')as f:
            w=csv.writer(f)
            w.writerow(['dataset','number','gpc_id','gb_id','label','relation','reached_stage','correct'])
            for r in rows:
                if limited and r['dataset']=='extended':continue
                v=pred.get(key(r),NEG)
                w.writerow([r['dataset'],r['number'],*key(r),r['label'],v,key(r) in pred,(v!=NEG if r['dataset']=='prior' else r['label']==v)])
        out[note]=result
    calculate('predictions.csv','final')
    if info['job']=='m1':
        calculate('coarse_predictions.csv','without_refinement')
    if info['job'] in ('m1','m90','m100'):
        a,b=read(d/'root_ids.json')
        removed={(r['a_id'],r['b_id'])for r in read(d/'roots_used.json') if not r['should_keep']}
        positives=p|{key(r)for r in e if r['label']!=NEG}
        lost=[(a[x],b[y])for x,y in positives if (a[x],b[y]) in removed]
        out['root']=dict(pruned=len(removed),false_pruned=len(set(lost)),false_prune_percent=100*len(set(lost))/len(removed) if removed else None,positive_union=len(positives),lost=len(lost),lost_recall_percent=100*len(lost)/len(positives))
    (d/'scores.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    comparison(d,out)
    print(d/'scores.json',d/'论文指标对照.csv')
    return out
if __name__=='__main__':
    if len(sys.argv)<2:sys.exit('python3 score.py runs目录下的某个完成目录 [更多目录]')
    for path in sys.argv[1:]:
        score(Path(path))
