"""Standalone automatic ADE20K variant. The manual text bank is not evaluated."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from mmseg.utils import register_all_modules
from phase2_evidence import split,prepare,extract
from phase2_eval import metric
from phase2_scale import text_bank
from phase2_text import embed
from phase2_validate import Projection
from phase3_auto import lexicon
from prompts.imagenet_template import openai_imagenet_template


def automatic_bank(m,classes):
    fixed=text_bank(m,'ade20k',classes)
    names=[s.strip() for s in classes]
    grouped=lexicon(names)
    other=sorted({w for values in grouped.values() for w in values})
    vectors=dict(zip(other,embed(m,other,openai_imagenet_template)))
    alias=fixed.clone()
    for i,name in enumerate(names):
        if not grouped[name]:continue
        candidates=torch.stack([vectors[w] for w in grouped[name]])
        rel=candidates@fixed.float().T
        own=rel[:,i].clone()
        rel[:,i]=-1
        weight=((own-.5*rel.amax(1))/.10).softmax(0)
        alias[i]=F.normalize((weight[:,None]*candidates).sum(0),dim=0).half()
    return {'alias':alias,'fixed':fixed}


def infer(model,image,meta,bank,static=False,disable_prior=False):
    projector=Projection(model,image,bank)
    hook=model.clip.visual.register_forward_hook(projector)
    try:
        p=extract(model,image,meta)
    finally:
        hook.remove()
    fixed=projector.result(p['base'],'fixed')
    alt=projector.result(p['base'],'alias')
    if static:
        scores=.5*(fixed+alt)
    else:
        def sal(x):
            grid=F.adaptive_avg_pool2d(x,(42,42)).flatten(1)
            return grid.topk(16,dim=1).values.mean(1)-grid.mean(1)
        similarity=(bank['alias'].float()*bank['fixed'].float()).sum(1)
        weights=torch.sigmoid((sal(alt)-sal(fixed))/.010+2*(similarity-.75)).clamp(.1,.9)
        scores=fixed+(alt-fixed)*weights[:,None,None]
    scores=scores+(p['refined']-p['base'])
    if not disable_prior:
        g=p['cls']
        scores=scores+.2*((g-g.mean())-.75*(.2-g).clamp_min(0))[:,None,None]
    return scores.argmax(0)


@torch.inference_mode()
def run(args):
    register_all_modules()
    torch.backends.cudnn.benchmark=True
    a,b=split('ade20k')
    order=(a+b)[:args.limit or None]
    model,loader=prepare('ade20k',order)
    bank=automatic_bank(model,loader.dataset.metainfo['classes'])
    args.out.mkdir(parents=True,exist_ok=False)
    records=[]
    for j,batch in enumerate(loader,1):
        d=model.data_preprocessor(batch,training=False)
        sample=d['data_samples'][0]; meta=sample.metainfo
        h,w=meta['img_shape'][:2]
        y=infer(model,d['inputs'][0,:,:h,:w],meta,bank,args.static,args.no_prior).cpu().numpy()
        gt=sample.gt_sem_seg.data[0].cpu().numpy()
        valid=gt!=255;gt,y=gt[valid],y[valid]
        records.append(np.stack([np.bincount(v,minlength=150) for v in (gt[y==gt],gt,y)],1))
        if j%100==0:print(j,flush=True)
    arr=np.stack(records)
    np.savez_compressed(args.out/'counts.npz',ids=order,alias=arr)
    result=dict(n=len(arr),static=args.static,prior=not args.no_prior,metrics=metric(arr.sum(0)),fields=['mIoU','aAcc'])
    (args.out/'summary.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--static',action='store_true')
    p.add_argument('--no-prior',action='store_true')
    run(p.parse_args())
