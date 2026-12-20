"""Audit ontology coverage and compare automated and manual word selection."""
from pathlib import Path
import csv
import numpy as np
from phase3_summary import table,measure


def run():
    root=Path('work_logs/phase3')
    with (root/'reports/lexicon.csv').open() as f:
        terms=list(csv.DictReader(f))
    ids={int(r['id']) for r in terms if r['synonym']}
    keep=np.array([i in ids for i in range(150)])
    lines=['# 词表覆盖与类别竞争','',
           '81 个类别从项目自带的 847 类词表获得同义表达。其他 69 类不直接改词，但仍参与竞争。按原型覆盖情况事后分组，不作筛选。',
           'alias_static 和 alias_auto 仅混合方式不同；fixed_prior 与 alias_prior 共用图像先验。phase2 是人工消歧对照。']
    cols=['fixed_C','alias_static','alias_auto','fixed_prior','alias_prior','phase2']
    values=[]
    for part in ['dev_ade','holdout_ade']:
        with np.load(root/part/'ade20k/counts.npz') as z:
            values.append({k:z[k].sum(0) for k in cols})
    rows=[]
    for subset,tables in [('留出',values[1]),('全量',{k:values[0][k]+values[1][k] for k in cols})]:
        for group,ids in [('有同义词',keep),('无同义词',~keep)]:
            row=[subset,group,int(ids.sum())]
            for k in cols:
                row.append(f'{np.nanmean(measure(tables[k])[2][ids]):.3f}')
            rows.append(row)
    table(lines,['划分','集合','类数',*cols],rows)
    with (root/'reports/ade20k/classes.csv').open() as f:
        full=[r for r in csv.DictReader(f) if r['part']=='all']
    out=[]
    for i,r in enumerate(full):
        out.append((float(r['alias_prior'])-float(r['phase2']),i,r))
    out.sort(key=lambda x:x[0])
    rows=[[r['name'],r['images'],'有' if keep[i] else '无',f"{float(r['phase2']):.2f}",f"{float(r['alias_prior']):.2f}",f'{v:+.2f}'] for v,i,r in out[:8]+out[-8:]]
    table(lines,['类名','图数','别名','上轮','自动','Δ'],rows)
    (root/'reports/ade20k/ontology.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines[5:12]))


if __name__=='__main__': run()
