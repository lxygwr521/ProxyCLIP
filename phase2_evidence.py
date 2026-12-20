"""Paired ProxyCLIP experiments: extract model evidence independently of labels."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules
from multigranular_segmentor import MultigranularProxyCLIP, native_cls
from proxyclip_multigranular import PATCH, PatchGrid, WindowEvidence
from proxyclip_refine import (CONFIDENCE, summarize_queries, select_prompts, decode_prompts,
                              _select_best_mask, bidirectional_fusion)
from collections import Counter

ROOTS = {'voc21':'/hy-tmp/VOCdevkit/VOC2012','ade20k':'/hy-tmp/ADEChallengeData2016'}
SEED = 20261220


def resize(x, size):
    return F.interpolate(x[None], size, mode='bilinear', align_corners=False)[0]


def split(name):
    n = {'voc21':1449, 'ade20k':2000}[name]
    indices = np.random.default_rng(SEED).permutation(n)
    return sorted(indices[:128].tolist()), sorted(indices[128:].tolist())


def prepare(name, indices):
    cfg = Config.fromfile('configs/cfg_'+name+'.py')
    cfg.test_dataloader.dataset.data_root = ROOTS[name]
    cfg.test_dataloader.dataset.indices = list(indices)
    cfg.test_dataloader.num_workers = 2
    loader = Runner.build_dataloader(cfg.test_dataloader)
    opts = dict(cfg.model)
    opts.pop('type')
    model = MultigranularProxyCLIP(**opts, use_mg_sg=True, use_bi_amr=True,
               sam2_checkpoint='checkpoints/sam2.1_hiera_tiny.pt').cuda().eval()
    assert (model.query_idx[model.query_idx>0].unique(return_counts=True)[1]==1).all()
    return model, loader


def clip_scores(model, x):
    features = native_cls(model.clip.visual, x.half())
    return F.normalize(features.float(),dim=1) @ model.query_features.float().T


def regional(model, image, masks):
    # Contrast a contextual crop with its background-attenuated view.
    crops = []
    h, w = image.shape[-2:]
    for mask in masks:
        yy, xx = torch.where(mask)
        t,b,l,r = int(yy.min()),int(yy.max())+1,int(xx.min()),int(xx.max())+1
        dy, dx = max(4,round((b-t)*.16)),max(4,round((r-l)*.16))
        sl = (slice(max(0,t-dy),min(h,b+dy)),slice(max(0,l-dx),min(w,r+dx)))
        crop = image[:,sl[0],sl[1]]
        crops.append(F.interpolate(torch.stack([crop, crop*(.15+.85*mask[sl].float())]),
                                   model.clip.visual.image_size,mode='bicubic',align_corners=False,antialias=True))
    if not crops:
        return image.new_empty((0,2,model.num_queries))
    return clip_scores(model,torch.cat(crops)).view(-1,2,model.num_queries)


def extract(model, image, meta):
    h,w = meta['img_shape'][:2]
    image = image[:,:h,:w]
    size = tuple(meta['ori_shape'][:2])
    grid = PatchGrid((h,w),tuple((n+7)//8*8 for n in (h,w)),size)
    ev = WindowEvidence(image,grid,model.num_queries,True,False)
    raw,cnt = model._collect_windows(image,dict(meta,ori_shape=(h,w)),ev)
    g = clip_scores(model,F.interpolate(image[None],model.clip.visual.image_size,mode='bicubic',
                                        align_corners=False,antialias=True))[0]
    base = resize(raw,size)
    pool = F.avg_pool2d(resize(base,(h,w)),PATCH,stride=PATCH,ceil_mode=True)
    args=(model.query_idx,model.num_classes,model.logit_scale,model.prob_thd,model.background_idx)
    cfg = model.bi_amr
    pred,margin=summarize_queries(pool,*args)
    prompts=select_prompts(pred.cpu().numpy(),margin.cpu().numpy(),grid,model.background_idx,
                           model.sam2_max_regions,cfg.negative_points)
    decoded=[]
    if prompts:
        decoded=decode_prompts(model.sam2_refiner._predictor_for(image.device),model._sam2_image(image,meta),
                               prompts,model.sam2_batch_size)
    pred,margin=summarize_queries(base,*args)
    stats=Counter()
    refined=bidirectional_fusion(base,decoded,grid,model.query_idx,pred,margin,cfg,stats)
    masks,labels,weights=[],[],[]
    for p,ms,qs in decoded:
        roi=grid.region_mask(torch.as_tensor(p.region,device=image.device))
        best=_select_best_mask(ms,qs,roi)
        if best is None or best[2]<cfg.min_iou:
            continue
        mask,q,_=best
        pure=float((mask&(pred==p.class_id)&(margin>=CONFIDENCE)).sum()/mask.sum())
        if pure<cfg.tau_purity:
            continue
        masks.append(mask)
        labels.append(p.class_id)
        weights.append(min(q,1.)*pure)
    assert len(masks)==stats['accepted_masks']
    views=regional(model,resize(image,size),masks)
    return dict(base=base,refined=refined,cls=g,local=resize(ev.local_sum/cnt,size),peak=ev.peak_window,
                q=model.query_idx,th=model.prob_thd,labels=labels,weights=weights,views=views,
                masks=torch.stack(masks) if masks else image.new_empty((0,*size),dtype=torch.bool))


def run(name,cache):
    indices,_=split(name)
    model,loader=prepare(name,indices)
    folder=cache/name
    folder.mkdir(exist_ok=True,parents=True)
    start=time.time()
    for j,batch in enumerate(loader):
        idx=indices[j]
        dest=folder/f'{idx:05}.pt'
        if dest.exists():
            continue
        data=model.data_preprocessor(batch,training=False)
        sample=data['data_samples'][0]
        pack=extract(model,data['inputs'][0],sample.metainfo)
        # Store logits at full precision, compact repeated views and sparse residuals.
        pack['local']=pack['local'].half()
        pack['refined']=(pack['refined']-pack['base']).to_sparse().coalesce()
        pack['file']=Path(sample.img_path).name
        pack['gt']=sample.gt_sem_seg.data[0].byte()
        pack={k:v.cpu() if torch.is_tensor(v) else v for k,v in pack.items()}
        tmp=dest.with_suffix('.tmp')
        torch.save(pack,tmp)
        tmp.replace(dest)
        if j==0 or (j+1)%16==0:
            print(name,j+1,round(time.time()-start,2),flush=True)
    print('cached',name,len(indices),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    args=p.parse_args()
    register_all_modules()
    torch.backends.cudnn.benchmark=True
    with torch.inference_mode():
        for name in ROOTS:
            run(name,args.cache)
