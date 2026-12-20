"""Paired image-wise checks on valid pixels, without rerunning the model."""
import argparse
import json
from pathlib import Path
import numpy as np


def analyze(folder):
    d=json.loads((folder/'summary.json').read_text())
    assert d['complete']
    images=[json.loads(line) for line in (folder/'images.jsonl').read_text().splitlines()]
    assert len(images)==d['processed']
    weights=np.array([x['valid'] for x in images])
    pairs=[('B0','A'),('B0','B'),('A','AB'),('B0','C'),('AB','ABC'),('B0','ABC'),('C','ABC'),
           ('B0','category'),('C_hard','C_select'),('C_hard','C_classify'),('C_hard','C_joint'),
           ('ABC_hard','ABC_select'),('ABC_hard','ABC_classify'),('ABC_hard','ABC_joint')]
    errors=np.array([[x[a+'_errors']-x[b+'_errors'] for a,b in pairs] for x in images])
    rng=np.random.default_rng(42)
    boot=[]
    for _ in range(40):
        ids=rng.integers(len(images),size=(50,len(images)))
        boot.append(100*errors[ids].sum(1)/weights[ids].sum(1)[:,None])
    low,high=np.percentile(np.vstack(boot),[2.5,97.5],axis=0)
    lines=['# 逐图配对检查','',
           '按每张图的有效像素错误数变化计胜负。净改善表示该图错转对的像素多于对转错；持平不代表预测逐像素相同。',
           '区间为按图片配对、有放回重采样 2,000 次的 aAcc 变化百分位区间，单位为百分点，随机种子 42。它不是 mIoU 的置信区间。含 GT 的条件仅用于诊断。','',
           '| 对照 | 净改善图 | 净损失图 | 持平 | ΔaAcc | 95% 区间 | 前 1% 图占正收益 |',
           '|---|---|---|---|---|---|---|']
    for j,(a,b) in enumerate(pairs):
        change=errors[:,j]
        delta=100*change.sum()/weights.sum()
        assert abs(delta-(d['metrics'][b]['aAcc']-d['metrics'][a]['aAcc']))<1e-6
        positive=np.maximum(change,0)
        share=sorted(positive,reverse=True)[:int(np.ceil(len(images)*.01))]
        lines.append(f'|{a} → {b}|{sum(change>0)}|{sum(change<0)}|{sum(change==0)}|{delta:+.3f}|[{low[j]:+.3f}, {high[j]:+.3f}]|{sum(share)/max(1,positive.sum()):.1%}|')
    (folder/'paired.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines[7:14]))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folders',type=Path,nargs='+')
    for folder in parser.parse_args().folders:
        analyze(folder)
