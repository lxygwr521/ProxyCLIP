"""Automatic lexical expansion from the bundled ontology, no hand-edited sense in auto arms."""
from pathlib import Path
import torch
import torch.nn.functional as F
from phase2_evidence import extract
from phase2_validate import Projection
from phase2_methods import standard,regions
from phase2_text import embed, SENSE
from phase2_scale import text_bank
from prompts.imagenet_template import openai_imagenet_template


def lexicon(words):
    grouped={w:[] for w in words}
    for row in Path('configs/cls_ade20k847.txt').read_text().splitlines():
        head,*rest=[s.strip() for s in row.split(',')]
        if head not in grouped:continue
        for text in rest:
            if text and text not in grouped and text not in grouped[head]:grouped[head].append(text)
    return grouped


def build(m,classes):
    words=[s.strip() for s in classes]
    fixed=text_bank(m,'ade20k',classes)
    manual=embed(m,[SENSE.get(w,w) for w in words],openai_imagenet_template).half()
    grouped=lexicon(words)
    other=sorted({s for v in grouped.values() for s in v})
    vec=embed(m,other,openai_imagenet_template)
    lookup=dict(zip(other,vec))
    avg=fixed.clone()
    phrase=fixed.clone()
    for i,w in enumerate(words):
        if not grouped[w]:continue
        candidates=torch.stack([lookup[s] for s in grouped[w]])
        rel=candidates@fixed.float().T
        # Favor text consistent with the parent and less likely to denote a rival.
        own=rel[:,i].clone()
        rel[:,i]=-1
        quality=own-.5*rel.amax(1)
        weights=(quality/.10).softmax(0)
        avg[i]=F.normalize((weights[:,None]*candidates).sum(0),dim=0).half()
        choices=[i for i,t in enumerate(grouped[w]) if len(t.split())>1]
        if choices:
            best=choices[int(quality[choices].argmax())]
            phrase[i]=candidates[best].half()
        else:
            phrase[i]=avg[i]
    return dict(fixed=fixed,manual=manual,alias=avg,phrase=phrase)


def ade(m,image,meta,stats,dev,bank):
    pr=Projection(m,image,bank)
    hook=m.clip.visual.register_forward_hook(pr)
    try:
        p=extract(m,image,meta)
    finally:
        hook.remove()
    base=p['base']
    delta=p['refined']-base
    yield 'B0',base.argmax(0)
    yield 'C',p['refined'].argmax(0)
    fixed=pr.result(base,'fixed')
    manual=pr.result(base,'manual')
    yield 'fixed_C',(fixed+delta).argmax(0)
    yield 'phase2',(manual+delta).argmax(0)
    del manual
    # Agreement between image-wide CLS and concentrated local responses. No GT or class-specific threshold.
    prior=(p['cls']-p['cls'].mean())-.75*(.20-p['cls']).clamp_min(0)
    prior=prior[:,None,None]
    for source in ('alias','phrase'):
        alt=pr.result(base,source)
        def sal(x):
            y=F.adaptive_avg_pool2d(x,(42,42)).flatten(1)
            return y.topk(16,dim=1).values.mean(1)-y.mean(1)
        advantage=sal(alt)-sal(fixed)
        # Stronger spatial peak with little semantic drift increases the alias weight.
        reliability=(bank[source].float()*bank['fixed'].float()).sum(1)
        weight=torch.sigmoid(advantage/.010+2*(reliability-.75)).clamp(.1,.9)
        auto=fixed+(alt-fixed)*weight[:,None,None]
        static=.5*(alt+fixed)
        scores=auto+delta
        yield source+'_static',(static+delta).argmax(0)
        yield source+'_auto',scores.argmax(0)
        yield source+'_prior',(scores+.2*prior).argmax(0)
        if dev:
            yield source+'_only',(alt+delta).argmax(0)
            yield source+'_static_prior',(static+delta+.2*prior).argmax(0)
            yield source+'_guard',(scores-.2*(.2-p['cls']).clamp_min(0)[:,None,None]).argmax(0)
        del alt,static,auto,scores
    # Keep the original region evidence as a control.
    d=regions(p,'contrast')
    yield 'fixed_region',(fixed+delta+d).argmax(0)
    yield 'fixed_prior',(fixed+delta+.2*prior).argmax(0)
