"""Export the automatic synonym inventory and its text-only weights."""
from pathlib import Path
import csv
import torch
import torch.nn.functional as F
from mmseg.utils import register_all_modules
from phase2_evidence import prepare
from phase2_text import embed
from phase2_scale import text_bank
from phase3_auto import lexicon
from prompts.imagenet_template import openai_imagenet_template


@torch.inference_mode()
def export():
    register_all_modules()
    m,loader=prepare('ade20k',[0])
    names=loader.dataset.metainfo['classes']
    words=[w.strip() for w in names]
    fixed=text_bank(m,'ade20k',names)
    syn=lexicon(words)
    alts=sorted({w for group in syn.values() for w in group})
    vectors=dict(zip(alts,embed(m,alts,openai_imagenet_template)))
    out=Path('work_logs/phase3/reports')
    out.mkdir(exist_ok=True,parents=True)
    with (out/'lexicon.csv').open('w') as f:
        wr=csv.writer(f);wr.writerow(['id','class','synonym','own_cosine','rival','rival_cosine','text_weight'])
        for i,w in enumerate(words):
            if not syn[w]:
                wr.writerow([i,w,'','','','','']);continue
            rel=torch.stack([vectors[s] for s in syn[w]])@fixed.float().T
            own=rel[:,i].clone();rel[:,i]=-1
            maxrel,rival=rel.max(1)
            weights=((own-.5*maxrel)/.10).softmax(0)
            for j,s in enumerate(syn[w]):
                wr.writerow([i,w,s,float(own[j]),words[int(rival[j])],float(maxrel[j]),float(weights[j])])
    print('classes',sum(bool(v) for v in syn.values()),'synonyms',sum(map(len,syn.values())))


if __name__=='__main__':export()
