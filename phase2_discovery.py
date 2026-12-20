"""Recalculate discovery metrics from per-image class counts."""
from pathlib import Path
import csv
import numpy as np

root=Path('work_logs/phase2')
with (root/'discovery.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['stage','dataset','group','n','mIoU','fixed_gt_mean_iou','aAcc','union_classes','gt_classes'])
    for stage in ('screen','compare','scale','text'):
        for path in sorted((root/stage).glob('*/image_counts.npz')):
            data=np.load(path)
            ref=np.load(root/'validation'/path.parent.name/'image_counts.npz')
            assert len(data['ids'])==128 and np.array_equal(data['ids'],ref['ids'][:128])
            for key in data.files:
                if key=='ids': continue
                assert np.array_equal(data[key][:,:,1],ref['B0'][:128,:,1])
                hit,gt,pr=data[key].sum(0).T
                iou=100*hit/np.maximum(1,gt+pr-hit)
                w.writerow([stage,path.parent.name,key,len(data['ids']),iou[gt+pr>0].mean(),iou[gt>0].mean(),
                            100*hit.sum()/gt.sum(),(gt+pr>0).sum(),(gt>0).sum()])
print('All discovery IDs and GT counts match frozen runs')
