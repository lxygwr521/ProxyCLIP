from pathlib import Path
import numpy as np
import json,hashlib
r=Path('work_logs/phase2')
checks={}
for name in ['voc21','ade20k','voc20']:
    d=r/'validation'/name
    meta=json.loads((d/'metrics.json').read_text())
    z=np.load(d/'image_counts.npz')
    assert meta['complete'] and len(z['ids'])==meta['n']
    item=checks[name]={'images':len(z['ids']),'valid_pixels':int(z['B0'][:,:,1].sum())}
    if name=='voc20':
        assert item['valid_pixels']==int(np.load(r/'validation/voc21/image_counts.npz')['B0'][:,1:,1].sum())
        continue
    ref=Path('work_logs/phase1/full')/name
    for k in ['B0','C','AB','ABC']:
        cm=np.loadtxt(ref/(k+'_confusion.csv'),delimiter=',',skiprows=1,dtype=np.int64)
        prev=np.stack([cm.diagonal(),cm.sum(1),cm.sum(0)],1)
        item[k+'_phase1_abs_count_difference']=int(abs(z[k].sum(0)-prev).sum())
    early=np.load(r/('scale' if name=='voc21' else 'text')/name/'image_counts.npz')
    item['dev_abs_difference']=int(abs(z['proposed'][:128]-early['mixsuppR' if name=='voc21' else 'specific_C']).sum())
    assert item['dev_abs_difference']==0
    singles=np.load(r/('single' if name=='voc21' else 'recheck')/name/'image_counts.npz')
    item['smoke_abs_difference']=int(abs(z['proposed'][:4]-singles['proposed']).sum())
    assert item['smoke_abs_difference']==0
print(json.dumps(checks,indent=2))
(r/'audit.json').write_text(json.dumps(checks,indent=2))
