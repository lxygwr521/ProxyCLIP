"""External-to-selection VOC2012 train split audit. Never fits parameters."""
import argparse
import hashlib
from pathlib import Path
import torch
from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules
from phase2_evidence import ROOTS
from multigranular_segmentor import MultigranularProxyCLIP
import phase3_run as driver


def prepare_train(name,indices):
    assert name=='voc21'
    cfg=Config.fromfile('configs/cfg_voc21.py')
    cfg.test_dataloader.dataset.data_root=ROOTS[name]
    cfg.test_dataloader.dataset.ann_file='ImageSets/Segmentation/train.txt'
    cfg.test_dataloader.num_workers=2
    loader=Runner.build_dataloader(cfg.test_dataloader)
    assert len(loader.dataset)==len(indices)
    opts=dict(cfg.model)
    opts.pop('type')
    model=MultigranularProxyCLIP(**opts,use_mg_sg=True,use_bi_amr=True,
        sam2_checkpoint='checkpoints/sam2.1_hiera_tiny.pt').cuda().eval()
    return model,loader


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.dev=False
    args.limit=0
    register_all_modules()
    torch.backends.cudnn.benchmark=True
    root=Path(ROOTS['voc21'])
    train,val=[(root/'ImageSets/Segmentation'/(s+'.txt')).read_text().splitlines() for s in ['train','val']]
    assert len(set(train))==len(train)==1464 and len(val)==1449 and not set(train)&set(val)
    def digests(ids):
        return {hashlib.sha256((root/'JPEGImages'/(i+'.jpg')).read_bytes()).digest() for i in ids}
    assert not digests(train)&digests(val)
    print('VOC train vs validation: 0 ID overlaps and 0 identical JPEG hashes.',flush=True)
    driver.prepare=prepare_train
    driver.split=lambda name:([],list(range(len(train))))
    with torch.inference_mode():
        driver.run('voc21',args)
