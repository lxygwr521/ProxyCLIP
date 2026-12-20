"""Rank paired failure and recovery cases without exporting source images."""
import argparse
import csv
import json
from pathlib import Path


def export(folder):
    summary=json.loads((folder/'summary.json').read_text())
    rows=[json.loads(line) for line in (folder/'images.jsonl').read_text().splitlines()]
    assert summary['complete'] and len(rows)==summary['processed']
    with (folder/'review_cases.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['from','to','direction','file','valid_pixels','net_correct','delta_accuracy_pp',
                         'source_errors','target_errors','prompts','accepted'])
        for src,dst in [('B0','A'),('B0','B'),('A','AB'),('B0','C'),('AB','ABC'),('B0','ABC'),('C','ABC'),
                        ('B0','category'),('C_hard','C_classify'),('C_hard','C_select')]:
            def delta(r):
                return r[src+'_errors']-r[dst+'_errors']
            ordered=sorted(rows,key=lambda r:delta(r)/max(r['valid'],1))
            for sign,listing in [(-1,ordered),(1,reversed(ordered))]:
                for r in list(listing)[:15]:
                    d=delta(r)
                    if d*sign<=0: continue
                    writer.writerow([src,dst,'loss' if sign<0 else 'gain',r['file'],r['valid'],d,round(100*d/r['valid'],4),
                                     r[src+'_errors'],r[dst+'_errors'],r.get(dst.split('_')[0]+'_prompts',''),
                                     r.get(dst.split('_')[0]+'_accepted','')])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folders',type=Path,nargs='+')
    for folder in parser.parse_args().folders:
        export(folder)
