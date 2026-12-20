"""Frozen transfer to the foreground-only VOC20 protocol (same images as VOC21)."""
import argparse
from pathlib import Path
import time
import json
import hashlib
from collections import defaultdict
import torch
import torch.nn.functional as F
import numpy as np
from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules
import custom_datasets
from multigranular_segmentor import MultigranularProxyCLIP
from phase2_evidence import ROOTS,split,extract
from phase2_methods import decision, regions
from phase2_eval import metric


def transfer(model,image,meta):
    p=extract(model,image,meta)
    x,c,q=p['base'],p['refined'],p['q']
    assert p['th']==0 and q.tolist()==list(range(20))
    reg=regions(p,'contrast')
    view=F.interpolate(image[None],(336,336),mode='bicubic',align_corners=False,antialias=True)
    ctx=model.forward_feature(view,logit_size=x.shape[-2:])[0].float()
    def sal(s):
        y=F.adaptive_avg_pool2d(s,(42,42))
        return (y*40).softmax(0).flatten(1).topk(12,1).values.mean(1)
    g=(sal(x)*sal(ctx)).sqrt()
    bias=.008*(g/g.max().clamp_min(.001)).clamp_min(.01).log()[:,None,None]
    mix=.65*x+.35*ctx+(c-x)
    return {k:v.argmax(0) for k,v in [('B0',x),('C',c),('C_region',c+reg),('mix_both',mix+reg),
                                       ('mix_support',mix+bias),('proposed',mix+bias+reg)]}


@torch.inference_mode()
def run(args):
    register_all_modules()
    torch.backends.cudnn.benchmark=True
    a,b=split('voc21')
    order=a+b
    cfg=Config.fromfile('configs/cfg_voc20.py')
    cfg.test_dataloader.dataset.data_root=ROOTS['voc21']
    cfg.test_dataloader.dataset.indices=order
    cfg.test_dataloader.num_workers=2
    loader=Runner.build_dataloader(cfg.test_dataloader)
    opts=dict(cfg.model)
    opts.pop('type')
    m=MultigranularProxyCLIP(**opts,use_mg_sg=True,use_bi_amr=True,
                             sam2_checkpoint='checkpoints/sam2.1_hiera_tiny.pt').cuda().eval()
    folder=args.out/'voc20'
    folder.mkdir(parents=True,exist_ok=False)
    records=defaultdict(list)
    start=time.monotonic()
    filenames=[]
    with (folder/'index.jsonl').open('w') as log:
        for j,batch in enumerate(loader,1):
            data=m.data_preprocessor(batch,training=False)
            sample=data['data_samples'][0]
            preds=transfer(m,data['inputs'][0],sample.metainfo)
            gt=sample.gt_sem_seg.data[0].cpu().numpy()
            valid=gt!=255
            truth=gt[valid]
            assert truth.max()<20
            for k,pred in preds.items():
                v=pred.cpu().numpy()[valid]
                records[k].append(np.stack([np.bincount(t,minlength=20) for t in (truth[v==truth],truth,v)],axis=1).astype('int32'))
            file=Path(sample.img_path).name
            filenames.append(file)
            log.write(json.dumps(dict(file=file,id=order[j-1]))+'\n')
            if j==1 or j%100==0 or j==len(order):
                log.flush()
                print(j,round(time.monotonic()-start,2),{k:round(metric(np.stack(v).sum(0))[0],3) for k,v in records.items()},flush=True)
    assert len(set(filenames))==len(order)==1449
    vo=[json.loads(s)['file'] for s in (args.out/'voc21/index.jsonl').read_text().splitlines()]
    assert vo==filenames
    arrays={k:np.stack(v) for k,v in records.items()}
    np.savez_compressed(folder/'image_counts.npz',ids=order,**arrays)
    results={subset:{k:metric(v[sl].sum(0)) for k,v in arrays.items()} for subset,sl in [('all',slice(None)),('dev',slice(128)),('holdout',slice(128,None))]}
    source={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in ('phase2_voc20.py','phase2_methods.py','phase2_evidence.py','phase2_eval.py')}
    meta=dict(metrics=results,classes=loader.dataset.metainfo['classes'],n=len(order),complete=True,source=source,seconds=time.monotonic()-start)
    (folder/'metrics.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args())
