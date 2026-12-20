"""Post-hoc stratification only; not part of inference or selection."""
import sys
import json
import numpy as np
from pathlib import Path


def run(root,name):
    folder=root/'validation'/name
    info=json.loads((folder/'metrics.json').read_text())
    assert info['complete']
    data=np.load(folder/'image_counts.npz')
    z={k:data[k][128:] for k in data.files if k!='ids'}
    person=[c.strip() for c in info['classes']].index('person')
    groups={'has_person':z['B0'][:,person,1]>0,'no_person':z['B0'][:,person,1]==0}
    lines=['# 留出样本事后分组', '', '仅依据真值划分子集用于分析。分组不进入推理。为避免缺席类的误检使分母变化，各子集 mIoU 只在该子集真值出现类上计算，组内可比，不与整体 mIoU 直接比较。净正确像素及逐图胜负均相对 C。','',
           '|组|图数|真值类数|方法|mIoU|ΔC|净正确像素|赢/平/负|','|---|---|---|---|---|---|---|---|']
    for group,mask in groups.items():
        if not mask.any():continue
        def score(k):
            hit,gt,pr=z[k][mask].sum(0).T
            iou=hit/np.maximum(1,pr+gt-hit)
            return iou[gt>0].mean()*100, int((gt>0).sum())
        for k in z:
            val,count=score(k)
            gain=(z[k][mask,:,0]-z['C'][mask,:,0]).sum(1)
            lines.append(f'|{group}|{mask.sum()}|{count}|{k}|{val:.3f}|{val-score("C")[0]:+.3f}|{gain.sum():+,}|{sum(gain>0)}/{sum(gain==0)}/{sum(gain<0)}|')
    (folder/'subgroups.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(name,*[r for r in lines if '|proposed|' in r or '|mix_both|' in r],sep='\n')


if __name__=='__main__':
    for name in sys.argv[1:]:run(Path('work_logs/phase2'),name)
