"""Stratify classes by typical relative area and compare archived CLS to this run."""
from pathlib import Path
import argparse
import json
import csv
from PIL import Image
import numpy as np


def run(path):
    info = json.loads((path/'settings.json').read_text())
    data = json.loads((path/'summary.json').read_text())
    assert data['complete'] and data['processed']==info['expected']
    labels = [s.strip() for s in data['classes']]
    voc = path.name == 'voc21'
    folder = Path(info['data'])/('SegmentationClass' if voc else 'annotations/validation')
    area = np.zeros(len(labels))
    seen = np.zeros_like(area)
    for line in (path/'images.jsonl').read_text().splitlines():
        row = json.loads(line)
        with Image.open(folder/Path(row['file']).with_suffix('.png')) as f:
            hist = np.bincount(np.asarray(f).ravel(),minlength=256)
        hist = hist[:21] if voc else hist[1:151]
        assert hist.sum()==row['valid']
        area += hist / hist.sum()
        seen += hist > 0
    share = area / np.maximum(1,seen)
    groups = np.array_split(np.argsort(share)[np.argsort(share) != (0 if voc else -1)],3)
    archive = Path('work_logs/multigranular')/path.name
    log = sorted((archive/'CLS').glob('*/*.log'))[-1]
    raw = log.read_text()
    assert f"[{info['expected']}/{info['expected']}]" in raw
    cls = [tuple(x.strip() for x in line.split('|')[1:3]) for line in raw.splitlines() if line.startswith('|')][1:]
    assert [k for k,v in cls]==labels
    scores = {'CLS':np.array([float(v) for _,v in cls])}
    for group in ['B0','A','B','AB','C','ABC']:
        with (path/f'{group}_class.csv').open() as f:
            scores[group]=np.array([float(r['iou']) for r in csv.DictReader(f)])
    out = ['# 面积分组对比','','按类别出现时占该图有效像素的平均比例排序，等分为三组。VOC21 排除背景。这里衡量类别，不区分同类实例。',
           f'CLS 引自历史全量日志 {log} 的逐类 IoU（两位小数），其他组由本轮混淆矩阵计算。','',
           '|分组|类数|平均面积范围|B0|CLS|A|A−CLS|C|ABC|','|---|---|---|---|---|---|---|---|---|']
    with (path/'area_classes.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['class','size','images','relative_area',*scores])
        for name,ids in zip(['小','中','大'],groups):
            for i in ids:
                writer.writerow([labels[i],name,int(seen[i]),share[i],*[v[i] for v in scores.values()]])
            s={k:np.nanmean(v[ids]) for k,v in scores.items()}
            out.append(f"|{name}|{len(ids)}|{share[ids].min():.2%} 至 {share[ids].max():.2%}|{s['B0']:.2f}|{s['CLS']:.2f}|{s['A']:.2f}|{s['A']-s['CLS']:+.2f}|{s['C']:.2f}|{s['ABC']:.2f}|")
    out.extend(['','## 本次与历史结果核对','','|组|日志 mIoU|本轮 mIoU|差值|','|---|---|---|---|'])
    for group in ['B0','A','B','AB','C','ABC']:
        text = (archive/group/'results.txt').read_text()
        prev = float(text.rsplit('mIoU: ',1)[1].splitlines()[0])
        new = data['metrics'][group]['mIoU']
        out.append(f'|{group}|{prev:.2f}|{new:.3f}|{new-prev:+.3f}|')
    print('\n'.join(out))
    (path/'area.md').write_text('\n'.join(out)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    run(parser.parse_args().path)
