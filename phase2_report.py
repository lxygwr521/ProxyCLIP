"""Audit, paired bootstrap and tables. Uses saved sufficient statistics only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def stats(count):
    hit,gt,pr=np.moveaxis(count.astype(float),-1,0)
    union=gt+pr-hit
    iou=100*hit/np.where(union>0,union,np.nan)
    acc=100*hit/np.where(gt>0,gt,np.nan)
    return np.nanmean(iou,axis=-1),100*hit.sum(-1)/gt.sum(-1),np.nanmean(acc,axis=-1),iou


def section(out,cols,rows):
    out.extend(['','|'+'|'.join(cols)+'|','|'+'---|'*len(cols)])
    for row in rows:
        out.append('|'+'|'.join(map(str,row))+'|')
    out.append('')


def analyze(root,name):
    folder=root/'validation'/name
    meta=json.loads((folder/'metrics.json').read_text())
    assert meta['complete']
    N={'voc21':1449,'voc20':1449,'ade20k':2000}[name]
    classes=[v.strip() for v in meta['classes']]
    files=[json.loads(s)['file'] for s in (folder/'index.jsonl').read_text().splitlines()]
    assert len(files)==len(set(files))==N
    with np.load(folder/'image_counts.npz') as z:
        ids=z['ids']
        assert np.array_equal(np.sort(ids),np.arange(N))
        assert np.array_equal(ids[:128],np.sort(np.random.default_rng(20261220).permutation(N)[:128]))
        raw={k:z[k] for k in z.files if k!='ids'}
    for file,sha in meta['source'].items():
        assert any(f.exists() and hashlib.sha256(f.read_bytes()).hexdigest()==sha
                   for f in [root/'frozen'/file,root/'tools'/file]),file
    for key,arr in raw.items():
        hit,gt,pred=np.moveaxis(arr,-1,0)
        assert np.array_equal(gt,raw['B0'][:,:,1]) and np.array_equal(gt.sum(1),pred.sum(1))
        assert (hit<=gt).all() and (hit<=pred).all()
        assert abs(stats(arr.sum(0))[0]-meta['metrics']['all'][key][0])<1e-6
    lines=[f'# {name}：冻结方案复核','',
           f'共 {N} 张，固定筛选 128 张，本轮留出 {N-128} 张；清单互斥、无重复。全量包含筛选图，留出用于评估本轮选择偏差。',
           '每张图片以 [交集像素、真实像素、预测像素] 保存各类计数。按组累计后计算指标，忽略 255，联合面积为 0 的类不进入该组均值。']
    results={}
    for split,sl in [('dev',slice(0,128)),('holdout',slice(128,None)),('all',slice(None))]:
        results[split]={k:stats(v[sl].sum(0)) for k,v in raw.items()}
    def value(s,k): return results[s][k][0]
    rows=[]
    for k in raw:
        allmetrics=results['all'][k]
        rows.append([k,f'{value("dev",k):.3f}',f'{value("holdout",k):.3f}',
                     f'{value("holdout",k)-value("holdout","B0"):+.3f}',
                     *[f'{x:.3f}' for x in allmetrics[:3]]])
    section(lines,['条件','筛选 mIoU','留出 mIoU','留出 ΔB0','全量 mIoU','全量 aAcc','全量 mAcc'],rows)
    with (folder/'classes.csv').open('w',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['split','class','gt','images',*raw])
        for s,sl in [('holdout',slice(128,None)),('all',slice(None))]:
            for i,label in enumerate(classes):
                gt=raw['B0'][sl,i,1]
                w.writerow([s,label,gt.sum(),int((gt>0).sum()),*[results[s][k][3][i] for k in raw]])
    lines.extend(['## 配对检验','',
      '只在留出图上，用相同图片索引配对重采样 2,000 次，逐次重新累计混淆计数，取 ΔmIoU 的 2.5% 和 97.5% 分位数。未调整多重比较，探索性区间。'])
    pairs=[('B0','proposed'),('C','proposed'),('ABC','proposed')]
    if name=='voc21':
        pairs += [('C','C_recover'),('C','C_region'),('C','C_both'),('C_no_threshold','C_both'),
                  ('C_both','mix_both'),('mix_both','proposed'),('mix_recover','proposed'),('mix_support','proposed')]
    elif name=='voc20':
        pairs=[('B0','proposed'),('C','proposed'),('C','C_region'),('C_region','mix_both'),
               ('mix_both','proposed'),('mix_support','proposed')]
    else:
        pairs += [('B0','fixed'),('fixed','specific'),('fixed_C','specific_C'),('specific','specific_C'),('specific_C','specific_region')]
    rng=np.random.default_rng(20261221)
    n=N-128
    weights=rng.multinomial(n,np.full(n,1/n),size=2000).astype(float)
    samples={k:stats((weights@v[128:].reshape(n,-1)).reshape(2000,len(classes),3))[0] for k,v in raw.items()}
    rows=[]
    for a,b in pairs:
        delta=samples[b]-samples[a]
        low,high=np.percentile(delta,[2.5,97.5])
        gap=results['holdout'][b][3]-results['holdout'][a][3]
        rows.append([a+' → '+b,f'{value("holdout",b)-value("holdout",a):+.3f}',
                     f'[{low:+.3f}, {high:+.3f}]',int((gap>1e-6).sum()),int((gap< -1e-6).sum())])
    section(lines,['对照','留出 ΔmIoU','95% 区间','改善类数','下降类数'],rows)
    for ref in (['B0','C','ABC'] if 'ABC' in raw else ['B0','C']):
        diff=results['all']['proposed'][3]-results['all'][ref][3]
        gain=np.argsort(-diff)[:5]
        loss=np.argsort(diff)[:5]
        lines.append(f'相对 {ref} 的全量均值变化（类别等权）：{np.nanmean(diff):+.3f}。')
        lines.append('')
        for desc,group,sign in [('提升',gain,1),('下降',loss,-1)]:
            lines.append('- '+desc+'：'+('、'.join(f'{classes[i]} {diff[i]:+.2f}' for i in group if sign*diff[i]>0) or '无'))
        lines.append('')
    if name=='voc21':
        ids2=np.arange(len(classes))!=classes.index('person')
        lines.append('## 排除 person 的敏感性分析')
        section(lines,['组','person IoU','其余 20 类均值','背景 IoU'],[[k,f'{v[3][~ids2][0]:.3f}',f'{v[3][ids2].mean():.3f}',f'{v[3][0]:.3f}'] for k,v in results['all'].items()])
    if name=='ade20k':
        lines.append('## 按词义调整分组')
        words=Path('configs/cls_ade20k.txt').read_text().splitlines()
        import ast
        tree=ast.parse((root/'frozen/phase2_text.py').read_text())
        replacements=next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign) and node.targets[0].id=='SENSE')
        groups={'词义调整':[i for i,k in enumerate(classes) if k in replacements],
                '仅调整空格':[i for i,k in enumerate(classes) if k not in replacements and words[i]!=k],
                '其他类别':[i for i,k in enumerate(classes) if k not in replacements and words[i]==k]}
        section(lines,['类别集合','类数','B0','fixed','specific','proposed','ABC'],[[k,len(ids2),*[f'{np.nanmean(results["all"][a][3][ids2]):.3f}' for a in ['B0','fixed','specific','proposed','ABC']]] for k,ids2 in groups.items() if ids2])
    with (folder/'paired_images.csv').open('w',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['file','id','split','valid',*raw])
        for j,file in enumerate(files):
            w.writerow([file,ids[j],'dev' if j<128 else 'holdout',raw['B0'][j,:,1].sum(),*[v[j,:,0].sum() for v in raw.values()]])
    (folder/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('PASS',name,N,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('datasets',nargs='+')
    p.add_argument('--root',type=Path,default=Path('work_logs/phase2'))
    args=p.parse_args()
    for name in args.datasets:analyze(args.root,name)
