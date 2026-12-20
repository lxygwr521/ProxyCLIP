"""Paired VOC21 diagnostic: separate category oracle ranking from renormalization."""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules
from proxyclip_segmentor import ProxyCLIPSegmentation
from phase1_diagnose import metrics, counts, ROOTS


def run(out):
    register_all_modules()
    cfg = Config.fromfile('configs/cfg_voc21.py')
    cfg.test_dataloader.dataset.data_root = ROOTS['voc21']
    cfg.test_dataloader.num_workers = 2
    loader = Runner.build_dataloader(cfg.test_dataloader)
    options = dict(cfg.model)
    options.pop('type')
    m = ProxyCLIPSegmentation(**options).cuda().eval()
    out.mkdir(parents=True, exist_ok=False)
    names = loader.dataset.metainfo['classes']
    nc = len(names)
    person = names.index('person')
    keys = ['B0','no_threshold','gt_rank','gt_rank_no_threshold','gt_renorm']
    cms = {key: np.zeros((nc,nc),np.int64) for key in keys}
    transitions = Counter()
    with torch.inference_mode():
        for i,batch in enumerate(loader,1):
            data=m.data_preprocessor(batch,training=False)
            sample=data['data_samples'][0]
            scores=m.forward_slide(data['inputs'],[sample.metainfo],m.slide_stride,m.slide_crop)[0]*m.logit_scale
            g=sample.gt_sem_seg.data[0].long()
            valid = g!=255
            gt=g[valid].cpu().numpy()
            present=torch.as_tensor(counts(gt,nc)>0,device=g.device)
            present[0]=True
            ok=present[m.query_idx,None,None]
            prob=scores.softmax(0)
            gtprob=scores.masked_fill(~ok,-torch.inf).softmax(0)
            def classify(p):
                classes=p.new_zeros((nc,*g.shape))
                classes.scatter_reduce_(0,m.query_idx[:,None,None].expand_as(p),p,reduce='amax')
                confidence,label=classes.max(0)
                return label.masked_fill(confidence<m.prob_thd,0), label
            base,raw=classify(prob)
            rank,rraw=classify(prob*ok)
            renorm,_=classify(gtprob)
            for key,pred in zip(keys,(base,raw,rank,rraw,renorm)):
                cms[key]+=counts(gt*nc+pred[valid].cpu().numpy(),nc**2).reshape(nc,nc)
            for name,x,y in [('remove_threshold',base,raw),('restrict',base,rank),('renorm',rank,renorm)]:
                changed=(x!=y)&valid
                transitions[name+'_fixed']+=int((changed&(y==g)).sum())
                transitions[name+'_broken']+=int((changed&(x==g)).sum())
            if i%100==0:
                print(i,flush=True)
    results={}
    for name,cm in cms.items():
        summary,(iou,rec,prec)=metrics(cm)
        summary.update(person_iou=iou[person],person_recall=rec[person],person_precision=prec[person],
                       background_iou=iou[0],background_recall=rec[0],background_as_person=int(cm[0,person]),
                       foreground_recall=100*cm.diagonal()[1:].sum()/cm[1:].sum())
        results[name]=summary
        np.savetxt(out/(name+'_confusion.csv'),cm,fmt='%d',delimiter=',',header=','.join(names),comments='')
    assert np.array_equal(cms['B0'],np.loadtxt(out.parent/'voc21/B0_confusion.csv',delimiter=',',skiprows=1,dtype=np.int64))
    assert np.array_equal(cms['gt_renorm'],np.loadtxt(out.parent/'voc21/category_confusion.csv',delimiter=',',skiprows=1,dtype=np.int64))
    obj=dict(images=i,metrics=results,transitions=transitions)
    (out/'summary.json').write_text(json.dumps(obj,indent=2))
    print(json.dumps(obj,indent=2))
    lines=['# VOC21 背景阈值与候选集合对照','',f'共 {i} 张。独立复跑的 B0 与 GT 重归一化混淆矩阵和主诊断逐元素相同。',
           'B0 使用官方阈值 0.2。no_threshold 只取消阈值。gt_rank 保留原概率分母，仅在 GT 出现类和背景中取最大；gt_rank_no_threshold 取消该阈值；gt_renorm 先限制类别，再重新 Softmax 并应用原阈值。后三项是诊断用真值对照。','',
           '|条件|mIoU|aAcc|背景召回|前景召回|person IoU|person 召回|person 精确率|背景误判为 person|',
           '|---|---|---|---|---|---|---|---|---|']
    for key,values in results.items():
        fields=['mIoU','aAcc','background_recall','foreground_recall','person_iou','person_recall','person_precision']
        lines.append('|'+key+'|'+'|'.join(f'{values[f]:.3f}' for f in fields)+f"|{values['background_as_person']:,}|")
    (out/'diagnosis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    run(parser.parse_args().out)
