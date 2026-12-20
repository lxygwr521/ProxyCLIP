"""Evaluate just one frozen method, or its direct control, without the parameter search."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from mmseg.utils import register_all_modules
from phase2_evidence import extract, prepare, split
from phase2_methods import decision, evidence, recover, regions
from phase2_text import banks
from phase2_validate import Projection
from phase2_eval import metric


def forward(model,image,meta,bank,method,spatial=True,verify=True,cross=True,support=True):
    h,w=meta['img_shape'][:2]
    image=image[:,:h,:w]
    pr=Projection(model,image,bank) if bank else None
    hook=model.clip.visual.register_forward_hook(pr) if pr else None
    try:
        p=extract(model,image,meta)
    finally:
        if hook:hook.remove()
    base=p['base']
    delta=p['refined']-base
    q,th=p['q'],p['th']
    if method=='C':
        return decision(p['refined'],q,th)
    if bank:
        return decision(pr.result(base,method)+delta,q,th)
    e=evidence(p)
    score=base
    if cross or support:
        view=F.interpolate(image[None],(336,336),mode='bicubic',align_corners=False,antialias=True)
        ctx=model.forward_feature(view,logit_size=base.shape[-2:])[0].float()
        if cross:
            score=.65*base+.35*ctx
    score=score+delta
    if support:
        def sal(x):
            y=F.adaptive_avg_pool2d(x,(42,42))
            return (y*40).softmax(0).flatten(1).topk(12,1).values.mean(1)
        joint=(sal(base)*sal(ctx)).sqrt()
        factor=joint/joint.max().clamp_min(.001)
        score=score+.008*(factor.clamp_min(.01).log()*e['fg'].float())[:,None,None]
    if verify:
        score=score+regions(p,'contrast')
    label=decision(score,q,th)
    return recover(label,score,p,e,'coherence') if spatial else label


@torch.inference_mode()
def run(args):
    name=args.dataset
    is_voc=name=='voc21'
    method=args.method or ('cross' if is_voc else 'specific')
    if method!='C' and (is_voc!=(method=='cross')):
        raise ValueError('cross is for VOC21; fixed and specific are for ADE20K')
    if method!='cross' and any((args.no_recover,args.no_verify,args.no_cross,args.no_support)):
        raise ValueError('These ablation switches are only valid with cross')
    dev,other=split(name)
    indices=dev+other
    if args.limit:
        indices=indices[:args.limit]
    model,loader=prepare(name,indices)
    classes=loader.dataset.metainfo['classes']
    bank={}
    if method in ('fixed','specific'):
        all_banks=banks(model,name,classes)
        bank={k:all_banks[k] for k in ('fixed','specific')}
    args.out.mkdir(parents=True,exist_ok=False)
    records=[]
    start=time.monotonic()
    for j,batch in enumerate(loader,1):
        data=model.data_preprocessor(batch,training=False)
        sample=data['data_samples'][0]
        pred=forward(model,data['inputs'][0],sample.metainfo,bank,method,not args.no_recover,
                     not args.no_verify,not args.no_cross,not args.no_support).cpu().numpy()
        gt=sample.gt_sem_seg.data[0].cpu().numpy()
        valid=gt!=255
        y,t=pred[valid],gt[valid]
        records.append(np.stack([np.bincount(v,minlength=len(classes)) for v in (t[t==y],t,y)],1).astype('int32'))
        if j%100==0: print(name,j,flush=True)
    records=np.stack(records)
    np.savez_compressed(args.out/'image_counts.npz',ids=indices,proposed=records)
    info=dict(dataset=name,method=method,n=len(indices),metrics=metric(records.sum(0)),fields=['mIoU','aAcc'],
              options={k:v for k,v in vars(args).items() if k.startswith('no_')},seconds=time.monotonic()-start)
    (args.out/'metrics.json').write_text(json.dumps(info,indent=2))
    print(info)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=['voc21','ade20k'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--method',choices=['C','cross','fixed','specific'])
    p.add_argument('--limit',type=int,default=0)
    for flag in ('recover','verify','cross','support'):
        p.add_argument('--no-'+flag,action='store_true')
    register_all_modules()
    torch.backends.cudnn.benchmark=True
    run(p.parse_args())
