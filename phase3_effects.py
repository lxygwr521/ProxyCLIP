"""Post-hoc checks for class dominance, paired net gains and concentration."""
import sys
import json
from pathlib import Path
import numpy as np
from phase3_summary import measure,table


def report(root,tag):
    name='ade20k' if tag=='ade20k' else 'voc21'
    voc=name=='voc21'
    part='transfer' if tag=='transfer' else 'holdout_voc' if voc else 'holdout_ade'
    folder=root/part/name
    meta=json.loads((folder/'summary.json').read_text()); assert meta['complete']
    files=[json.loads(s)['file'] for s in (folder/'files.jsonl').read_text().splitlines()]
    data=np.load(folder/'counts.npz')
    labels=[s.strip() for s in meta['classes']]
    valid=data['B0'][:,:,1].sum(1)
    pairs=[('phase2','add_geometry'),('phase2','add_verify'),('phase2','unbiased_verify'),
           ('no_bias','unbiased_verify'),('C','confirm'),('C','relabel'),('add_geometry','add_verify')] if voc else [
                ('phase2','alias_prior'),('fixed_C','alias_prior'),('alias_static','alias_auto'),('fixed_prior','alias_prior')]
    lines=['# 事后敏感性分析：'+tag,'','只使用留出集或额外划分；均不参与模型选择。逐图净纠正为正确像素数的增量。去掉增益最大类只在计算均值时排除一个类别，不重做预测。', '']
    rows=[]; cases=[]
    for a,b in pairs:
        gap=measure(data[b].sum(0))[2]-measure(data[a].sum(0))[2]
        gain=(data[b][:,:,0]-data[a][:,:,0]).sum(1)
        peak=int(np.nanargmax(gap));worst=int(np.nanargmin(gap))
        pos=np.maximum(gain,0)
        concentration=pos[np.argsort(-pos)[:int(np.ceil(len(gain)*.01))]].sum()/max(1,pos.sum())
        rows.append([a+' → '+b,f'{np.nanmean(gap):+.3f}',labels[peak],f'{gap[peak]:+.2f}',
                     f'{np.nanmean(np.delete(gap,peak)):+.3f}',labels[worst],f'{gap[worst]:+.2f}',
                     f'{gain.sum():+,}',f'{concentration:.1%}'])
        order=np.argsort(gain/np.maximum(valid,1))
        for i in [order[0],order[-1]]:cases.append([a+' → '+b,files[i],f'{gain[i]:+,}',f'{100*gain[i]/valid[i]:+.2f}'])
    table(lines,['对照','ΔmIoU','升幅最大','ΔIoU','排除该类','降幅最大','ΔIoU','净正确像素','前1%图片占正收益'],rows)
    if voc:
        rows=[]
        for mask,desc in [(data['C'][:,15,1]>0,'含人'),(data['C'][:,15,1]==0,'不含人')]:
            for a,b in pairs[:4]:
                g=data[a][mask,:,1].sum(0)>0
                gap=measure(data[b][mask].sum(0))[2]-measure(data[a][mask].sum(0))[2]
                rows.append([desc,int(mask.sum()),a+' → '+b,f'{gap[g].mean():+.3f}',f'{gap[g & (np.arange(21)!=15)].mean():+.3f}'])
        lines+=['按图像内真值存在类计算子集均值，仅作组内比较。']
        table(lines,['子集','图数','对照','ΔmIoU','排除 person'],rows)
    lines+=['以下为各对照按逐图准确率变化排序的两端样本。']
    table(lines,['对照','文件','净纠正','ΔaAcc'],cases)
    (root/'reports'/tag/'effects.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines[4:13]))


if __name__=='__main__':
    for name in sys.argv[1:]:report(Path('work_logs/phase3'),name)
