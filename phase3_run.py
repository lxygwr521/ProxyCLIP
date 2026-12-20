"""Phase 3: shared inference without GT, followed by paired evaluation."""
import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mmseg.utils import register_all_modules
from phase2_evidence import extract, prepare, split
from phase2_methods import decision, evidence, recover, regions, standard
from phase2_eval import metric


def region_parts(p, stats):
    # Match phase2 contrast exactly, but split confirmation and relabeling by source.
    q=p['q']
    confirm,change=[torch.zeros_like(p['base']) for _ in range(2)]
    stats['masks']+=len(p['labels'])
    if not p['labels']:
        return confirm,change
    views=p['views']
    masks=p['masks'].flatten(1).float()
    dense=standard((masks@p['base'].flatten(1).T)/masks.sum(1,keepdim=True).clamp_min(1))
    score=standard(views.mean(1))+.45*dense+.4*standard(views[:,1]-views[:,0])
    for i,label in enumerate(p['labels']):
        best=score[i].argmax()
        win=q[best]
        gap=score[i,best]-score[i,q==label].max()
        if win!=label and (gap<.65 or q[views[i,0].argmax()]!=win or q[views[i,1].argmax()]!=win):
            continue
        if p['th'] and win==0: continue
        match=bool(win==label)
        stats['confirm' if match else 'relabel']+=1
        gains=confirm if match else change
        strength=min(.060,.035*p['weights'][i]+.012*float(gap))
        gains[best]=torch.maximum(gains[best],p['masks'][i].float()*strength)
    return confirm,change


def voc(m,image,meta,stats,dev):
    p=extract(m,image,meta)
    q,th=p['q'],p['th']
    e=evidence(p)
    x,c=p['base'],p['refined']
    confirm,change=region_parts(p,stats)
    reg=torch.maximum(confirm,change)
    if dev: torch.testing.assert_close(reg,regions(p,'contrast'),rtol=0,atol=0)
    dec=lambda s:decision(s,q,th)
    rescue=lambda s:recover(dec(s),s,p,e,'coherence')
    ctx=m.forward_feature(F.interpolate(image[None],(336,336),mode='bicubic',align_corners=False,
                                      antialias=True),logit_size=x.shape[-2:])[0].float()
    def sal(s):
        y=F.adaptive_avg_pool2d(s,(42,42))
        return (y*40).softmax(0).flatten(1).topk(12,1).values.mean(1)
    agree=(sal(x)*sal(ctx)).sqrt()
    support=agree/agree.max().clamp_min(.001)
    bias=.008*(support.clamp_min(.01).log()*e['fg'].float())[:,None,None]
    mix=.65*x+.35*ctx+(c-x)
    z=mix+reg
    rank=mix+bias+reg
    yield 'B0',dec(x)
    yield 'C',dec(c)
    yield 'confirm',dec(c+confirm)
    yield 'relabel',dec(c+change)
    yield 'both',dec(c+reg)
    yield 'no_bias',rescue(z)
    old=rescue(rank)
    yield 'phase2',old
    # Add only a foreground winner that was rejected by the biased decision.
    raw=rescue(z)
    top=q[rank.argmax(0)]
    consensus=(q[ctx.argmax(0)]==raw)&(q[x.argmax(0)]==raw)
    same=(raw==top)
    def restore(mask):
        return torch.where((old==0)&(raw!=0)&mask,raw,old)
    yield 'rank_agree',restore(same)
    yield 'view_agree',restore(consensus)
    yield 'union',restore(consensus|same)
    yield 'reclaim',restore(torch.ones_like(same))
    # Per-class calibration: high evidence relative to the class peak, not all classes.
    prob=(z*40).softmax(0).amax(0)
    peak=e['spatial'].flatten()[z.argmax(0)]
    reliable=prob>.5*peak
    yield 'adaptive',restore(reliable|consensus)
    yield 'strict',restore(reliable&consensus)
    yield 'mask_vote',restore((reg.max(0).values>0)|consensus)
    from phase3_proposals import missed
    extras=missed(m,image,meta,p,z,rank,old,e,stats)
    for tag in ('geometry','verify','open'):
        gain=extras.get(tag)
        new=rescue(rank+gain) if gain is not None else old
        yield 'add_'+tag,new
        yield 'only_bg_'+tag,torch.where(old==0,new,old)
        if tag=='verify':
            yield 'unbiased_verify',rescue(z+gain) if gain is not None else raw
            yield 'adaptive_verify',torch.where((old==0)&(new==0)&consensus,raw,new)
    if dev:
        yield 'intersection',restore(same&consensus)
        yield 'dual',torch.where((raw==0)&(old!=0)&(q[z.argmax(0)]!=old),raw,restore(consensus))
        yield 'boost',rescue(mix+bias+1.65*reg)
        yield 'spatial',rescue(z+bias*torch.sigmoid((z.amax(0,keepdim=True)-z-.003)/.006))
        yield 'margin',rescue(z+bias*.5)


def run(name,args):
    first,rest=split(name)
    indices=first if args.dev else rest
    if args.limit:indices=indices[:args.limit]
    out=args.out/name
    out.mkdir(parents=True,exist_ok=False)
    m,loader=prepare(name,indices)
    names=loader.dataset.metainfo['classes']
    n=len(names)
    if name=='ade20k':
        from phase3_auto import build,ade
        bank=build(m,names)
    t=time.monotonic()
    stats=Counter()
    rows=defaultdict(list)
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path('.').glob('phase3*.py')}
    def save(j,complete):
        arr={k:np.stack(v) for k,v in rows.items()}
        scores={k:metric(v.sum(0)) for k,v in arr.items()}
        stage=dict(dataset=name,n=j,complete=complete,dev=args.dev,elapsed=time.monotonic()-t,
                   stats=dict(stats),classes=list(names),hashes=hashes,scores=scores)
        tmp=out/'status.tmp'
        tmp.write_text(json.dumps(stage,indent=2))
        tmp.replace(out/'summary.json')
        if complete or j%250==0:
            np.savez_compressed(out/'counts.npz',ids=indices[:j],**arr)
        print(name,j,round(stage['elapsed'],1),sorted([(round(v[0],3),k) for k,v in scores.items()],reverse=True)[:5],flush=True)
    with (out/'files.jsonl').open('w') as f:
        for j,batch in enumerate(loader,1):
            data=m.data_preprocessor(batch,training=False)
            sample=data['data_samples'][0]
            meta=sample.metainfo
            image=data['inputs'][0,:,:meta['img_shape'][0],:meta['img_shape'][1]]
            if name=='voc21':
                predictions=dict(voc(m,image,meta,stats,args.dev))
            else:
                predictions=dict(ade(m,image,meta,stats,args.dev,bank))
            gt=sample.gt_sem_seg.data[0].cpu().numpy()
            valid=gt!=255
            truth=gt[valid]
            area=np.bincount(truth,minlength=n)
            outputs=torch.stack(list(predictions.values())).byte().cpu().numpy()
            for method,y in zip(predictions,outputs):
                pred=y[valid]
                hit=np.bincount(truth[truth==pred],minlength=n)
                rows[method].append(np.stack((hit,area,np.bincount(pred,minlength=n)),1).astype(np.int32))
            f.write(json.dumps(dict(file=Path(meta['img_path']).name,id=indices[j-1]))+'\n')
            if j==1 or j%50==0:
                f.flush()
                save(j,False)
    assert len(loader)==len(indices)
    save(len(indices),True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--dev',action='store_true')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--datasets',nargs='+',choices=('voc21','ade20k'),default=['voc21','ade20k'])
    args=p.parse_args()
    register_all_modules()
    torch.backends.cudnn.benchmark=True
    with torch.inference_mode():
        for name in args.datasets:run(name,args)
