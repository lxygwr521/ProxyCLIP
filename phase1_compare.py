from pathlib import Path
import csv,json,sys
import numpy as np


def compare(path):
    labels=json.loads((path/'summary.json').read_text())['classes']
    def rows(tag):
        with (path/(tag+'.csv')).open() as f:
            return list(csv.DictReader(f))
    def col(tag,key):
        data=rows(tag)
        assert [r['class'] for r in data]==labels
        return np.array([float(v[key]) for v in data])
    area=rows('area_classes')
    seen={v['class']:int(v['images']) for v in area}
    if path.name=='voc21':
        seen['background']='-'
    scores = {s: col(s+'_class','iou') for s in ['B0','A','B','AB','C','ABC','C_hard','C_select','C_classify','category']}
    delta = [('B0','A'),('B0','B'),('B0','C'),('A','AB'),('AB','ABC'),('B0','ABC'),('B0','category'),('C_hard','C_select'),('C_hard','C_classify')]
    names = ['class','images','gt_pixels','B_coverage','AB_coverage', *scores.keys(),*[a+'_to_'+b for a,b in delta]]
    cover=[]
    for k in ['B','AB']:
        denom=col(k+'_coverage','gt_images')
        cover.append(np.divide(col(k+'_coverage','covered_images'),denom,where=denom>0,out=np.full_like(denom,np.nan)))
    with (path/'comparison.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(names)
        totals=col('B0_class','gt')
        for i,label in enumerate(labels):
            w.writerow([label,seen[label.strip()],int(totals[i]),*[v[i] for v in cover],*[v[i] for v in scores.values()],*[scores[b][i]-scores[a][i] for a,b in delta]])
    lines=['# 类别变化排名','', 'Δ 为后者减前者的 IoU 百分点，括号为出现该类别的图片数。仅单独列出变化最大的 5 个正、负类别；完整数据见 comparison.csv。','']
    for a,b in delta:
        gap=scores[b]-scores[a]
        pos=np.where(gap>1e-8)[0]; neg=np.where(gap < -1e-8)[0]
        ordered=lambda ids:sorted(ids,key=lambda i:-abs(gap[i]))[:5]
        names=lambda ids:'，'.join(f'{labels[i].strip()} {gap[i]:+.2f} ({seen[labels[i].strip()]})' for i in ordered(ids))
        lines.extend([f'## {a} → {b}', '',f'- 提升 {len(pos)} 类：{names(pos)}',f'- 下降 {len(neg)} 类：{names(neg)}',''])
    (path/'comparison.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines[:19]))


if __name__=='__main__':
    for folder in sys.argv[1:]:
        compare(Path(folder))
