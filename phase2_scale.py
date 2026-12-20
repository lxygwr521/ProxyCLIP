"""Cross-scale semantic verification, no use of labels in prediction."""
import argparse
from pathlib import Path
import time
from collections import defaultdict
import torch
import numpy as np
import torch.nn.functional as F
from mmseg.utils import register_all_modules
from phase2_evidence import split, prepare
from phase2_methods import decision, regions, recover, evidence
from phase2_eval import metric
from prompts.imagenet_template import openai_imagenet_template
from proxyclip_segmentor import get_cls_idx


def text_bank(model,name,classes):
    # Only restore spaces from class metadata, with the original query order.
    orig,_=get_cls_idx('configs/cls_'+name+'.txt')
    fixed=model.query_features.clone()
    for i,(text,c) in enumerate(zip(orig,model.query_idx.tolist())):
        canonical=classes[c].strip()
        if text==canonical or text!=canonical.replace(' ',''):
            continue
        tokens=model.tokenizer([f(canonical) for f in openai_imagenet_template]).cuda()
        emb=model.clip.encode_text(tokens)
        fixed[i]=F.normalize(F.normalize(emb,dim=-1).mean(0),dim=0)
    return fixed


def extra(model,image,size,bank):
    q=model.query_features
    model.query_features=bank
    try:
        view=F.interpolate(image[None],(336,336),mode='bicubic',align_corners=False,antialias=True)
        context=model.forward_feature(view,logit_size=size)[0].float()
        corrected=model.forward_slide(image[None],[dict(ori_shape=size)],model.slide_stride,model.slide_crop)[0]
    finally:
        model.query_features=q
    return corrected,context


def classify(p,fix,ctx):
    base=p['base']
    c=p['refined']
    q,th=p['q'],p['th']
    e=evidence(p)
    dec=lambda x:decision(x,q,th)
    bonus=regions(p,'contrast')
    delta=c-base
    def fusion(s):
        return recover(dec(s),s,p,e,'coherence') if th else dec(s)
    yield 'B0',dec(base)
    yield 'C',dec(c)
    yield 'R',fusion(c+bonus)
    yield 'fixed',dec(fix)
    yield 'context',dec(ctx)
    blend=.65*fix+.35*ctx
    yield 'mix',dec(blend)
    yield 'mixC',dec(blend+delta)
    yield 'mixR',fusion(blend+delta+bonus)
    def sal(x):
        y=F.adaptive_avg_pool2d(x,(42,42))
        return (y*40).softmax(0).flatten(1).topk(12,1).values.mean(1)
    agree=(sal(fix)*sal(ctx)).sqrt()
    support=agree/agree.max().clamp_min(.001)
    fg=e['fg'].float()
    joint=(support.clamp_min(.01).log()*fg)[:,None,None]
    cls=(p['cls']-p['cls'][e['fg']].mean())[:,None,None]*fg[:,None,None]
    for k,s in [('mixcls',blend+.20*cls),('mixsupp',blend+.008*joint),
                ('mixboth',blend+.006*joint+.15*cls),('support',fix+.008*joint)]:
        yield k,dec(s+delta)
        if th: yield k+'R',fusion(s+delta+bonus)
    margin=fix-fix.amax(0,keepdim=True)
    top=ctx-ctx.amax(0,keepdim=True)
    bounded=fix+.35*(top-margin).clamp(-.05,.05)
    yield 'bounded',dec(bounded+delta)
    yield 'boundedR',fusion(bounded+delta+bonus)
    yield 'contextC',dec(ctx+delta)


def run(name,args):
    indices=split(name)[0]
    model,loader=prepare(name,indices)
    out=args.out/name
    out.mkdir(exist_ok=False,parents=True)
    bank=text_bank(model,name,loader.dataset.metainfo['classes'])
    print(name,'text changes',int((bank!=model.query_features).any(1).sum()),flush=True)
    records=defaultdict(list)
    start=time.time()
    for j,batch in enumerate(loader):
        data=model.data_preprocessor(batch,training=False)
        sample=data['data_samples'][0]
        p=torch.load(args.cache/name/f'{indices[j]:05}.pt',map_location='cuda',weights_only=True)
        assert p['file']==Path(sample.img_path).name
        p['refined']=p['base']+p['refined'].to_dense()
        gt=p.pop('gt').cpu().numpy()
        valid=gt!=255
        truth=gt[valid]
        fix,ctx=extra(model,data['inputs'][0],gt.shape,bank)
        preds=dict(classify(p,fix,ctx))
        stack=torch.stack(list(preds.values())).byte().cpu().numpy()
        n=model.num_classes
        for key,y in zip(preds,stack):
            v=y[valid]
            records[key].append(np.stack([np.bincount(t,minlength=n) for t in (truth[v==truth],truth,v)],1).astype('int32'))
        del p,fix,ctx,preds
        if j%32==0 or j+1==len(indices):
            print(name,j+1,round(time.time()-start,1),{k:round(metric(np.stack(v).sum(0))[0],3) for k,v in records.items()},flush=True)
    np.savez_compressed(out/'image_counts.npz',ids=indices,**{k:np.stack(v) for k,v in records.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cache',type=Path,default=Path('/hy-tmp/proxyclip_phase2'))
    args=parser.parse_args()
    register_all_modules()
    torch.backends.cudnn.benchmark=True
    with torch.inference_mode():
        for name in ('ade20k','voc21'):
            run(name,args)
