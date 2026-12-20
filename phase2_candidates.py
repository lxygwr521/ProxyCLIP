"""Calibrated image evidence and local competition; reference is unlabeled."""
import os
from pathlib import Path
from functools import lru_cache
import torch
import torch.nn.functional as F
from phase2_methods import standard, evidence, recover, decision, regions
from phase2_reference import signature
from phase2_evidence import split


@lru_cache(None)
def reference(name):
    folder=Path(os.getenv('PHASE2_REFERENCE','work_logs/phase2/reference'))
    ref=torch.load(folder/(name+'.pt'),map_location='cuda',weights_only=True)
    assert ref['indices']==split(name)[0]
    return ref['mean'],ref['std']


def priors(p,e):
    fg=e['fg']
    ref,st=reference('voc21' if p['th'] else 'ade20k')
    cur=signature(p)
    assert ref.shape==cur.shape
    # Center before measuring excess; avoid turning a general change in contrast into presence.
    dc=(cur-ref)[:,fg]
    centered=dc-dc.mean(-1,keepdim=True)
    z=(centered/st[:,fg].clamp_min(.008)).clamp(-3,4)
    global_z,window_z,mean_z,peak_z,prob_z=z
    reliability=(.4*global_z+.2*window_z+.25*peak_z+.15*prob_z)
    high=torch.maximum(global_z,window_z)
    low=torch.minimum(high,torch.maximum(peak_z,prob_z))
    def expand(x):
        a=cur.new_zeros(cur.shape[-1])
        a[fg]=x
        return a[:,None,None]
    return { 'z':expand(reliability), 'g':expand(global_z),
             'cal':expand(.55*centered[0]+.45*centered[1]),
             'common':expand(ref[2,fg].mean()-ref[2,fg]),
             'low':expand(low), 'peak':expand(peak_z), 'strong':expand(high),
             'prior':expand(torch.maximum(peak_z,prob_z)) }


def adjust(p,e,pr,kind):
    fg=e['fg'][:,None,None]
    z=pr['z']
    if kind=='common': return .45*pr['common']
    if kind=='global': return .008*pr['g']
    if kind=='cal': return .38*pr['cal']
    if kind=='z': return .010*z
    if kind=='zstrong': return .020*z
    if kind=='veto': return -.024*(.5-pr['low']).clamp(0,1.5)*fg
    if kind=='dual': return .009*z+.25*pr['common']
    if kind=='guard': return -.028*(.55-pr['strong']).clamp(0,1.4)*torch.sigmoid(-pr['prior'])*fg
    if kind=='rescue': return -.022*(.9-torch.maximum(pr['strong'],pr['prior'])).clamp(0,1.6)*fg
    if kind=='local':
        centered=p['local']-p['local'][fg.flatten()].mean(0,keepdim=True)
        return .008*z+.20*(centered-pr['cal']).clamp(-.04,.04)*fg
    if kind=='place':
        s=p['base']
        plausible=(s-s.amax(0,keepdim=True)+.024)/.010
        return torch.sigmoid(plausible)*(.009*z+.25*pr['common'])
    if kind=='rawcls':
        g=p['cls']
        return (.2*(g-g[e['fg']].mean())-.2*(.2-g).clamp_min(0))[:,None,None]*fg
    raise KeyError(kind)


def compare(p):
    q,th=p['q'],p['th']
    e=evidence(p)
    pr=priors(p,e)
    c=p['refined']
    dec=lambda s:decision(s,q,th)
    yield 'B0',dec(p['base'])
    yield 'C',dec(c)
    bonus=regions(p,'contrast')
    if th:
        from phase2_methods import semantic
        for name,s in [('verify',c+bonus),('reject',semantic(p,e,'reject')),
                       ('reject_verify',semantic(p,e,'reject')+bonus)]:
            yield name+'_spatial',recover(dec(s),s,p,e,'coherence')
            yield name+'_adaptive',recover(dec(s),s,p,e,'adaptive')
    for k in ['rawcls','common','global','cal','z','zstrong','veto','dual','guard','rescue','local','place']:
        bias=adjust(p,e,pr,k)
        s=c+bias
        pred=dec(s)
        yield k,pred
        if th:
            yield k+'_spatial',recover(pred,s,p,e,'coherence')
            s=s+bonus
            yield k+'_joint',recover(dec(s),s,p,e,'coherence')
        else:
            yield k+'_region',dec(s+bonus)


def locked(p):
    raise RuntimeError('Not selected yet')
