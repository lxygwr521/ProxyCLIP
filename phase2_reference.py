"""Compute an unlabeled reference from the 128 development images only."""
import torch
from pathlib import Path
import argparse
import torch.nn.functional as F
from phase2_evidence import ROOTS,split


def signature(p):
    x=F.adaptive_avg_pool2d(p['base'],(48,48)).flatten(1)
    return torch.stack([p['cls'],p['peak'],x.mean(1),x.topk(23,dim=1).values.mean(1),
                        (40*x).softmax(0).topk(23,dim=1).values.mean(1)])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    for name in ROOTS:
        idx,_=split(name)
        features=[]
        for i in idx:
            p=torch.load(args.cache/name/f'{i:05}.pt',weights_only=True,map_location='cuda')
            features.append(signature(p).cpu())
        table=torch.stack(features)
        assert table.isfinite().all()
        torch.save(dict(mean=table.mean(0),std=table.std(0),indices=idx),args.out/(name+'.pt'))
        print(name,table.shape,flush=True)
