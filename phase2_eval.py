import argparse
import json
import time
import hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from mmseg.utils import register_all_modules
from phase2_evidence import split, extract, prepare
from phase2_methods import screen


def evidence_stream(name,part,cache):
    dev,rest=split(name)
    if part=='dev':
        for idx in dev:
            pack=torch.load(cache/name/f'{idx:05}.pt',map_location='cuda',weights_only=True)
            pack['refined']=pack['base']+pack['refined'].to_dense()
            pack['local']=pack['local'].float()
            yield idx,pack
    else:
        indices=rest if part=='holdout' else dev if part=='recheck' else sorted(dev+rest)
        model,loader=prepare(name,indices)
        for i,batch in enumerate(loader):
            d=model.data_preprocessor(batch,training=False)
            sample=d['data_samples'][0]
            pack=extract(model,d['inputs'][0],sample.metainfo)
            pack['gt']=sample.gt_sem_seg.data[0].byte()
            pack['file']=Path(sample.img_path).name
            yield indices[i],pack


def metric(table):
    hit,gt,pr=table.astype(np.float64).T
    keep=(gt+pr)>0
    return [float(100*np.mean(hit[keep]/(gt+pr-hit)[keep])),float(100*hit.sum()/gt.sum())]


def run(name,args):
    out=args.out/name
    out.mkdir(exist_ok=False,parents=True)
    methods=screen
    if args.methods!='screen':
        from phase2_candidates import compare, locked
        methods=compare if args.methods=='compare' else locked
    files=['phase2_methods.py','phase2_evidence.py','phase2_eval.py']
    if args.methods!='screen': files.append('phase2_candidates.py')
    records=defaultdict(list)
    ids=[]
    start=time.time()
    n=21 if name=='voc21' else 150
    hashes={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in files}
    def save(done):
        arrays={k:np.stack(v) for k,v in records.items()}
        scores={k:metric(v.sum(0)) for k,v in arrays.items()}
        info=dict(part=args.part,methods=args.methods,seconds=round(time.time()-start,2),n=len(ids),complete=done,
                  metrics=scores,fields=['mIoU','aAcc'],source=hashes)
        tmp=out/'metrics.tmp'
        tmp.write_text(json.dumps(info,indent=2))
        tmp.replace(out/'metrics.json')
        if done or len(ids)%250==0:
            np.savez_compressed(out/'image_counts.npz',ids=np.array(ids),**arrays)
        print(name,len(ids),info['seconds'],{k:round(v[0],3) for k,v in scores.items()},flush=True)
    with (out/'index.jsonl').open('w') as f:
        for idx,pack in evidence_stream(name,args.part,args.cache):
            truth=pack.pop('gt').cpu().numpy().astype(np.int32)
            valid=truth!=255
            gt=truth[valid]
            count=np.bincount(gt,minlength=n)
            assert len(count)==n
            preds=dict(methods(pack))
            vals=torch.stack(list(preds.values())).byte().cpu().numpy()
            for k,y in zip(preds,vals):
                v=y[valid]
                assert v.max()<n
                pr=np.bincount(v,minlength=n)
                hit=np.bincount(gt[v==gt],minlength=n)
                records[k].append(np.stack([hit,count,pr],axis=1).astype('int32'))
            ids.append(idx)
            f.write(json.dumps(dict(id=idx,file=pack['file'],masks=len(pack['labels'])))+'\n')
            del preds,pack
            if len(ids)==1 or len(ids)%50==0:
                f.flush()
                save(False)
            if args.limit and len(ids)>=args.limit: break
    save(True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--part',choices=['dev','holdout','full','recheck'],default='dev')
    p.add_argument('--methods',choices=['screen','compare','locked'],default='screen')
    p.add_argument('--datasets',nargs='+',default=['voc21','ade20k'])
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--cache',type=Path,default=Path('/hy-tmp/proxyclip_phase2'))
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    register_all_modules()
    torch.backends.cudnn.benchmark=True
    with torch.inference_mode():
        for name in a.datasets: run(name,a)
