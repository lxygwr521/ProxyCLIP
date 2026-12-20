"""Frozen paired evaluation: every method receives the same visual evidence."""
import argparse
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from mmseg.utils import register_all_modules
from phase2_evidence import split, prepare, resize, extract
from phase2_methods import decision, evidence, regions, recover
from phase2_eval import metric
from phase2_text import banks
from proxyclip_multigranular import PATCH, Transport, PatchGrid, WindowEvidence
from multigranular_segmentor import starts


class Projection:
    """Collect additional text scores from the exact same original CLIP tokens."""
    def __init__(self,m,image,banks):
        self.model=m
        self.banks=banks
        h,w=image.shape[-2:]
        self.count=image.new_zeros((h,w))
        self.maps={}
        self.slots={}
        for k,v in banks.items():
            ids=(v!=m.query_features).any(1).nonzero().flatten()
            self.slots[k]=ids
            self.maps[k]=image.new_zeros((len(ids),h,w))
        c,s=m.slide_crop,m.slide_stride
        self.boxes=iter((y,x,min(c,h-y),min(c,w-x)) for y in starts(h,c,s) for x in starts(w,c,s))

    def __call__(self,module,args,out):
        if len(args)<2 or args[1] is None:
            return
        y,x,h,w=next(self.boxes)
        l,_,t,_=self.model.compute_padsize(h,w,56)
        ph,pw=args[1].shape[-2:]
        v=F.normalize(out[0],dim=-1)
        for k,bank in self.banks.items():
            ids=self.slots[k]
            if not len(ids):continue
            z=(v @ bank.T).T.reshape(len(bank),ph,pw)
            self.maps[k][:,y:y+h,x:x+w]+=resize(z[ids],args[0].shape[-2:])[:,t:t+h,l:l+w]
        self.count[y:y+h,x:x+w]+=1

    def result(self,base,k):
        assert torch.all(self.count>0)
        out=base.clone()
        ids=self.slots[k]
        if len(ids): out[ids]=resize(self.maps[k]/self.count,base.shape[-2:])
        return out


def voc_methods(m,image,p):
    x=p['base']
    c=p['refined']
    q,th=p['q'],p['th']
    dec=lambda s:decision(s,q,th)
    e=evidence(p)
    reg=regions(p,'contrast')
    rescue=lambda s:recover(dec(s),s,p,e,'coherence')
    view=F.interpolate(image[None],(336,336),mode='bicubic',align_corners=False,antialias=True)
    ctx=m.forward_feature(view,logit_size=x.shape[-2:])[0].float()
    def sal(s):
        y=F.adaptive_avg_pool2d(s,(42,42))
        return (y*40).softmax(0).flatten(1).topk(12,1).values.mean(1)
    agree=(sal(x)*sal(ctx)).sqrt()
    support=agree/agree.max().clamp_min(.001)
    bias=.008*(support.clamp_min(.01).log()*e['fg'].float())[:,None,None]
    mix=.65*x+.35*ctx+(c-x)
    yield 'no_threshold',decision(x,q,0.)
    yield 'C_no_threshold',decision(c,q,0.)
    yield 'C_recover',rescue(c)
    yield 'C_region',dec(c+reg)
    yield 'C_both',rescue(c+reg)
    yield 'mix_both',rescue(mix+reg)
    yield 'mix_support',dec(mix+bias)
    yield 'mix_recover',rescue(mix+bias)
    yield 'proposed',rescue(mix+bias+reg)


def paired(m,image,meta,name,bank):
    h,w=meta['img_shape'][:2]
    size=tuple(meta['ori_shape'][:2])
    image=image[:,:h,:w]
    grid=PatchGrid((h,w),tuple((n+7)//8*8 for n in (h,w)),size)
    ev=WindowEvidence(image,grid,m.num_queries,True,True)
    pr=Projection(m,image,bank) if bank else None
    hook=m.clip.visual.register_forward_hook(pr) if pr else None
    try:
        dense,count=m._collect_windows(image,dict(meta,ori_shape=(h,w)),ev)
    finally:
        if hook: hook.remove()
    # Reuse this window pass in the original C extractor, preserving raw logits.
    original=m._collect_windows
    def reuse(im,info,target):
        target.local_sum=ev.local_sum
        target.peak_window=ev.peak_window
        return dense,count
    m._collect_windows=reuse
    try:
        p=extract(m,image,meta)
    finally:
        m._collect_windows=original
    q,th=p['q'],p['th']
    dec=lambda x:decision(x,q,th)
    preds={'B0':dec(p['base']),'C':dec(p['refined'])}
    if bank:
        delta=p['refined']-p['base']
        for k in bank:
            scores=pr.result(p['base'],k)
            preds[k]=dec(scores)
            preds[k+'_C']=dec(scores+delta)
            if k=='specific':
                preds['proposed']=preds[k+'_C']
                preds['specific_region']=dec(scores+delta+regions(p,'contrast'))
            del scores
        del delta,pr
    else:
        preds.update(voc_methods(m,image,p))
    del p
    ab=m._semantic_correction(image[None],dense,count,ev)
    coarse=F.avg_pool2d(ab,PATCH,stride=PATCH,ceil_mode=True)
    logits=resize(ab,size)
    preds['AB']=dec(logits)
    refined=m.sam2_refiner.refine(logits,coarse,grid,lambda:m._sam2_image(image,meta),m)
    preds['ABC']=dec(refined)
    return preds


def run(name,args):
    out=args.out/name
    out.mkdir(parents=True,exist_ok=False)
    dev,rest=split(name)
    order=dev+rest
    if args.limit:order=order[:args.limit]
    m,loader=prepare(name,order)
    m.transport=Transport()
    classes=loader.dataset.metainfo['classes']
    bank={}
    if name=='ade20k':
        all_banks=banks(m,name,classes)
        bank={k:all_banks[k] for k in ('fixed','specific')}
    n=m.num_classes
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path('.').glob('phase2*.py')}
    stats=defaultdict(list)
    start=time.monotonic()
    def save(i,done):
        arrays={k:np.stack(v) for k,v in stats.items()}
        summary={}
        for subset,sl in [('dev',slice(0,128)),('holdout',slice(128,None)),('all',slice(None))]:
            if i<=128 and subset=='holdout': continue
            summary[subset]={k:metric(v[sl].sum(0)) for k,v in arrays.items()}
        tmp=out/'metrics.tmp'
        tmp.write_text(json.dumps(dict(n=i,complete=done,seconds=round(time.monotonic()-start,2),
          source=hashes,classes=list(classes),order=order[:i],fields=['mIoU','aAcc'],metrics=summary),indent=2))
        tmp.replace(out/'metrics.json')
        if i%250==0 or i==128 or done:
            np.savez_compressed(out/'image_counts.npz',ids=order[:i],**arrays)
        print(name,i,round(time.monotonic()-start,1),{k:round(v[0],3) for k,v in summary['all'].items()},flush=True)
    with (out/'index.jsonl').open('w') as log:
        for j,batch in enumerate(loader,1):
            data=m.data_preprocessor(batch,training=False)
            sample=data['data_samples'][0]
            preds=paired(m,data['inputs'][0],sample.metainfo,name,bank)
            gt=sample.gt_sem_seg.data[0].cpu().numpy()
            valid=gt!=255
            truth=gt[valid]
            count=np.bincount(truth,minlength=n)
            pred=torch.stack(list(preds.values())).byte().cpu().numpy()
            for k,y in zip(preds,pred):
                v=y[valid]
                hit=np.bincount(truth[v==truth],minlength=n)
                stats[k].append(np.stack([hit,count,np.bincount(v,minlength=n)],axis=1).astype('int32'))
            log.write(json.dumps(dict(id=order[j-1],file=Path(sample.img_path).name))+'\n')
            if j==1 or j%50==0 or j==128:
                log.flush()
                save(j,False)
    assert len(loader)==len(order)
    save(len(order),True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--datasets',nargs='+',default=['voc21','ade20k'])
    p.add_argument('--limit',type=int,default=0)
    args=p.parse_args()
    register_all_modules()
    torch.backends.cudnn.benchmark=True
    with torch.inference_mode():
        for name in args.datasets:run(name,args)
