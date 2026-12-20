"""Phase 3 reproducible class metrics, paired CIs, and leakage checks."""
import argparse
from collections import Counter
import csv
import json
import hashlib
from pathlib import Path
import numpy as np


def read(root,part,name):
    folder=root/part/name
    meta=json.loads((folder/'summary.json').read_text())
    assert meta['complete']
    files=[json.loads(s) for s in (folder/'files.jsonl').read_text().splitlines()]
    with np.load(folder/'counts.npz') as f:
        items={k:f[k] for k in f.files if k!='ids'}
        assert np.array_equal(f['ids'],[r['id'] for r in files])
    assert len(files)==meta['n']==len(set(r['file'] for r in files))
    for k,arr in items.items():
        assert np.array_equal(arr[:,:,1],items['C'][:,:,1])
        assert (arr[:,:,0]<=arr[:,:,1]).all() and (arr[:,:,0]<=arr[:,:,2]).all()
        assert (arr[:,:,1].sum(1)==arr[:,:,2].sum(1)).all()
        assert abs(measure(arr.sum(0))[0]-meta['scores'][k][0])<1e-6
    for key in ['phase3_run.py','phase3_proposals.py' if name=='voc21' else 'phase3_auto.py']:
        assert hashlib.sha256((root/'frozen'/key).read_bytes()).hexdigest()==meta['hashes'][key]
    return meta,files,items


def measure(x):
    hit,gt,pred=np.moveaxis(x.astype(float),-1,0)
    union=gt+pred-hit
    iou=100*hit/np.where(union,union,np.nan)
    return np.nanmean(iou,axis=-1),100*hit.sum(-1)/gt.sum(-1),iou


def table(out,cols,rows):
    out.extend(['','|'+'|'.join(cols)+'|','|'+'---|'*len(cols)])
    for row in rows:out.append('|'+'|'.join(map(str,row))+'|')
    out.append('')


def summarize(root,tag):
    transfer=tag=='transfer'
    voc=tag!='ade20k'
    name='voc21' if voc else 'ade20k'
    primary='add_geometry' if voc else 'alias_prior'
    part='transfer' if transfer else 'holdout_voc' if voc else 'holdout_ade'
    info,files,held=read(root,part,name)
    labels=[v.strip() for v in info['classes']]
    N=1464 if transfer else 1321 if voc else 1872
    assert len(files)==N
    stats=Counter(info['stats'])
    if transfer:
        dev={};full=held;index=files
        assert not {r['file'] for r in files}&{r['file'] for t in ['dev_proposal','holdout_voc'] for r in read(root,t,name)[1]}
    else:
        initial,devfiles,dev=read(root,'dev_proposal' if voc else 'dev_ade',name)
        stats.update(initial['stats'])
        index=devfiles+files
        assert len(devfiles)==128 and len(set(r['file'] for r in index))==N+128
        assert sorted(r['id'] for r in index)==list(range(N+128))
        assert np.array_equal(sorted(np.random.default_rng(20261220).permutation(N+128)[:128]),[r['id'] for r in devfiles])
        full={k:np.concatenate([dev[k],a]) for k,a in held.items()}
    out=root/'reports'/tag
    out.mkdir(exist_ok=True,parents=True)
    lines=[f'# {tag} 复核报告','',f'主候选 {primary}。评估 {N} 张，合并 {len(index)} 张。每图统计仅计算有效标注，指标先累加计数再取均值。',
           'transfer 使用 VOC2012 train 全部图片，仅作冻结后推理，不训练、不计入标准验证；其他两组沿用第二阶段的筛选和留出划分。']
    old=root.parent/'phase2/validation'/name
    control={}
    if not transfer and (old/'image_counts.npz').exists():
        prev=[json.loads(x) for x in (old/'index.jsonl').read_text().splitlines()]
        assert [r['file'] for r in prev]==[r['file'] for r in index]
        with np.load(old/'image_counts.npz') as z:
            for key,ref in [('B0','B0'),('C','C'),('phase2','proposed')]:
                assert np.array_equal(full[key][:,:,1],z[ref][:,:,1])
                control[key]=float(measure(full[key].sum(0))[0]-measure(z[ref].sum(0))[0])
            if not voc:
                full['ABC_old']=z['ABC']; held['ABC_old']=z['ABC'][128:];dev['ABC_old']=z['ABC'][:128]
    stats_summary={'source':info['hashes'],'count':N,'old_deltas':control,'stats':dict(stats),'metrics':{},'comparisons':{}}
    rows=[]
    for k in full:
        h,a,_=measure(held[k].sum(0));v,acc,ious=measure(full[k].sum(0))
        d=float(measure(dev[k].sum(0))[0]) if k in dev else None
        rows.append([k,'-' if d is None else f'{d:.3f}',f'{h:.3f}',f'{v:.3f}',f'{acc:.3f}',f'{v-measure(full["phase2"].sum(0))[0]:+.3f}'])
        stats_summary['metrics'][k]=dict(dev=d,held=h,full=v,aAcc=acc)
    table(lines,['方法','筛选','留出或迁移','合并 mIoU','合并 aAcc','相对 phase2'],rows)
    pairs=[('B0',primary),('C',primary),('phase2',primary)]
    if voc:
        pairs.extend([('C','confirm'),('C','relabel'),('C','both'),('confirm','both'),('relabel','both'),
                      ('phase2','only_bg_geometry'),('add_geometry','add_verify'),('add_verify','add_open'),
                      ('no_bias','unbiased_verify'),('phase2','adaptive_verify'),('phase2','unbiased_verify')])
    else:
        pairs.extend([('fixed_C','alias_static'),('alias_static','alias_auto'),('alias_auto','alias_prior'),
                      ('fixed_prior','alias_prior'),('fixed_C','alias_prior'),('phase2','phrase_prior')])
        if 'ABC_old' in held:pairs.append(('ABC_old',primary))
    rng=np.random.default_rng(20261222)
    weights=rng.multinomial(N,np.full(N,1/N),size=2000).astype(float)
    boot={k:measure((weights@arr.reshape(N,-1)).reshape(-1,len(labels),3))[0] for k,arr in held.items()}
    rows=[]
    for a,b in pairs:
        diff=measure(held[b].sum(0))[0]-measure(held[a].sum(0))[0]
        low,high=np.percentile(boot[b]-boot[a],[2.5,97.5])
        per_image=(held[b][:,:,0]-held[a][:,:,0]).sum(1)
        change=measure(held[b].sum(0))[2]-measure(held[a].sum(0))[2]
        stats_summary['comparisons'][a+'->'+b]=[float(v) for v in (diff,low,high)]
        rows.append([a+' → '+b,f'{diff:+.3f}',f'[{low:+.3f}, {high:+.3f}]',int((change>0).sum()),int((change<0).sum()),int((per_image>0).sum()),int((per_image<0).sum())])
    lines+=['## 配对比较','','留出/迁移样本按图片有放回重采样 2,000 次，每次重新累计各类交集和并集。95% 百分位区间，未校正多重比较。逐图胜负按有效像素净纠正数计算。']
    table(lines,['比较','ΔmIoU','95%区间','类升','类降','图胜','图负'],rows)
    with (out/'classes.csv').open('w',encoding='utf-8') as f:
        wr=csv.writer(f);wr.writerow(['part','name','images','pixels',*full])
        for label,arrays in [('evaluation',held),('all',full)]:
            gt=arrays['B0'][:,:,1];scores=[measure(x.sum(0))[2] for x in arrays.values()]
            for i,word in enumerate(labels):wr.writerow([label,word,(gt[:,i]>0).sum(),gt[:,i].sum(),*[x[i] for x in scores]])
    with (out/'images.csv').open('w',encoding='utf-8') as f:
        wr=csv.writer(f);wr.writerow(['id','filename','subset','valid',*full])
        for i,item in enumerate(index):
            wr.writerow([item['id'],item['file'],'transfer' if transfer else 'dev' if i<128 else 'held',full['B0'][i,:,1].sum(),*[v[i,:,0].sum() for v in full.values()]])
    lines+=['## 类别损益','']
    for a,b in [('phase2',primary),('C','both') if voc else ('fixed_C',primary)]:
        diff=measure(full[b].sum(0))[2]-measure(full[a].sum(0))[2]
        lines.append(f'{b} 对 {a}，合并样本：')
        lines.append('')
        for desc,sign in [('升',1),('降',-1)]:
            parts=[f'{labels[i]} {diff[i]:+.3f}' for i in np.argsort(-diff*sign) if diff[i]*sign>0]
            lines.append('- '+desc+'：'+('、'.join(parts[:5]) or '无'))
        lines.append('')
    if voc:
        lines.extend(['## 分支与敏感性','',str(dict(stats)),''])
        rows=[]
        for k in ('B0','C','confirm','relabel','both','phase2','add_geometry','only_bg_geometry','add_verify','unbiased_verify'):
            iou=measure(full[k].sum(0))[2]
            rows.append([k,f'{iou[15]:.3f}',f'{np.delete(iou,15).mean():.3f}',f'{iou[0]:.3f}'])
        table(lines,['方法','person','其余20类','背景'],rows)
        for key in ['confirm','relabel','both']:
            count=int((full[key]!=full['C']).any((1,2)).sum())
            lines.append(f'- {key} 相对 C 有逐类统计变化的图数：{count}。')
    if control:
        lines.extend(['','## 相对上一轮同名控制组的全量 mIoU 舍入差','',str(control)])
    (out/'result.json').write_text(json.dumps(stats_summary,indent=2))
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(tag, 'PASS',len(index),stats_summary['comparisons']['phase2->'+primary])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('work_logs/phase3'))
    p.add_argument('tags',nargs='+',choices=['voc21','ade20k','transfer'])
    args=p.parse_args()
    for tag in args.tags:summarize(args.root,tag)
