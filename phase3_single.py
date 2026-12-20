"""Single VOC21 phase-3 inference and a paired, GPU-synchronized benchmark."""
import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from mmseg.utils import register_all_modules
from phase2_evidence import extract, prepare, split
from phase2_eval import metric
from phase2_methods import decision, evidence, recover, regions
from phase3_fast_proposals import missed


@contextmanager
def sam_session(m,device,shared,stats):
    """One predictor per input. decode_prompts normally resets after each batch of prompts."""
    refiner=m.sam2_refiner
    predictor=refiner._predictor_for(device)
    original_set,original_reset=predictor.set_image,predictor.reset_predictor
    state={}
    def set_image(image):
        stats['set_requests']+=1
        if shared and 'image' in state:
            assert np.array_equal(state['image'],image), 'SAM2 reuse attempted across different inputs'
            return
        original_set(image)
        stats['encodings']+=1
        if shared:state['image']=image
    try:
        predictor.set_image=set_image
        if shared:predictor.reset_predictor=lambda:None
        yield
    finally:
        predictor.set_image=original_set
        predictor.reset_predictor=original_reset
        original_reset()


def infer(m,image,meta,method,stats):
    shared=method.endswith('_reuse')
    key=method.removesuffix('_reuse')
    with sam_session(m,image.device,shared,stats):
        p=extract(m,image,meta)
        q,th=p['q'],p['th']
        e=evidence(p)
        x=p['base']
        reg=regions(p,'contrast')
        ctx=m.forward_feature(F.interpolate(image[None],(336,336),mode='bicubic',align_corners=False,
                                          antialias=True),logit_size=x.shape[-2:])[0].float()
        def sal(s):
            return (F.adaptive_avg_pool2d(s,(42,42))*40).softmax(0).flatten(1).topk(12,1).values.mean(1)
        agree=(sal(x)*sal(ctx)).sqrt()
        bias=.008*((agree/agree.max().clamp_min(.001)).clamp_min(.01).log()*e['fg'].float())[:,None,None]
        mix=.65*x+.35*ctx+(p['refined']-x)
        z=mix+reg
        rank=mix+bias+reg
        def rescue(s):return recover(decision(s,q,th),s,p,e,'coherence')
        if key=='phase2':return rescue(rank)
        gains=missed(m,image,meta,p,z,rank,rank[0],e,stats,geometry_only=key=='add_geometry')
        score=z if key=='unbiased_verify' else rank
        tag='geometry' if key=='add_geometry' else 'verify'
        return rescue(score+gains[tag]) if gains else rescue(score)


@torch.inference_mode()
def main(args):
    register_all_modules()
    torch.backends.cudnn.benchmark=True
    a,b=split('voc21')
    order=a+b
    if args.limit:order=order[:args.limit]
    model,loader=prepare('voc21',order)
    args.out.mkdir(exist_ok=False,parents=True)
    methods=['phase2','add_geometry_reuse','add_verify','add_verify_reuse'] if args.bench else [args.method]
    records={k:[] for k in methods}
    counters={k:Counter() for k in methods}
    timing={k:[] for k in methods}
    mismatch=[]
    for j,batch in enumerate(loader):
        data=model.data_preprocessor(batch,training=False)
        sample=data['data_samples'][0]
        h,w=sample.metainfo['img_shape'][:2]
        image=data['inputs'][0,:,:h,:w]
        outputs={}
        # Rotate evaluation order so no version is always first on a new shape.
        off=j%len(methods)
        for k in methods[off:]+methods[:off]:
            torch.cuda.synchronize()
            start=time.perf_counter()
            pred=infer(model,image,sample.metainfo,k,counters[k] if j>=args.warmup else Counter())
            torch.cuda.synchronize()
            if j>=args.warmup:timing[k].append(1000*(time.perf_counter()-start))
            outputs[k]=pred.cpu().numpy()
        if args.bench:
            mismatch.append(int((outputs['add_verify']!=outputs['add_verify_reuse']).sum()))
        gt=sample.gt_sem_seg.data[0].cpu().numpy()
        valid=gt!=255
        gt=gt[valid]
        for k,pred in outputs.items():
            y=pred[valid]
            records[k].append(np.stack([np.bincount(t,minlength=21) for t in (gt[y==gt],gt,y)],1))
        if j%20==0:print(j+1,'done',flush=True)
    summary=dict(images=len(order),warmup=args.warmup,stats=counters,mismatched_pixels=sum(mismatch),
                 metrics={k:metric(np.stack(v).sum(0)) for k,v in records.items()},
                 ms={k:dict(mean=float(np.mean(v)),median=float(np.median(v)),p90=float(np.percentile(v,90))) for k,v in timing.items()})
    np.savez_compressed(args.out/'counts.npz',ids=order,**{k:np.stack(v) for k,v in records.items()})
    (args.out/'times.json').write_text(json.dumps(timing))
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)
    if args.bench:assert sum(mismatch)==0


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--warmup',type=int,default=4)
    p.add_argument('--bench',action='store_true')
    p.add_argument('--method',default='add_geometry',choices=['phase2','add_geometry','add_verify','unbiased_verify','add_geometry_reuse','add_verify_reuse'])
    args=p.parse_args()
    if args.warmup<0 or (args.limit and args.limit<=args.warmup):p.error('need data after warmup')
    main(args)
