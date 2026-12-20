"""Training-free candidate verification. Inference takes no labels or dataset IDs."""
import torch
import torch.nn.functional as F


def standard(x):
    return (x-x.mean(-1,keepdim=True))/x.std(-1,keepdim=True).clamp_min(.005)


def decision(scores,q,threshold):
    values,idx=scores.max(0)
    labels=q[idx]
    if threshold:
        conf=(scores*40).softmax(0).amax(0)
        labels=labels.masked_fill(conf<threshold,0)
    return labels


def evidence(p):
    base,q=p['base'],p['q']
    fg=q!=0 if p['th'] else torch.ones_like(q,dtype=torch.bool)
    # Resolve relevance by agreement across visual views and spatial evidence.
    x=F.adaptive_avg_pool2d(base,(48,48)).flatten(1)
    g=standard(p['cls'][fg])
    w=standard(p['peak'][fg])
    peak=standard(x[fg].topk(23,dim=1).values.mean(1))
    strength=.45*g+.25*w+.30*peak
    spatial=(x*40).softmax(0)[fg].topk(23,dim=1).values.mean(1)
    support=torch.maximum(strength, standard(spatial)*.7)
    def expand(z):
        values=base.new_zeros(len(q))
        values[fg]=z
        return values[:,None,None]
    return dict(cls=expand(g),strength=expand(strength),support=expand(support),
                spatial=expand(spatial),fg=fg)


def semantic(p,e,kind):
    s=p['refined']
    z=e['strength']
    support=e['support']
    if kind=='original':
        return s
    if kind=='cls':
        return s + .2*(p['cls']-p['cls'][e['fg']].mean())[:,None,None]*e['fg'][:,None,None]
    if kind=='consensus':
        return s + .012*z.clamp(-2,3)
    if kind=='reject':
        return s - .035*(.85-support).clamp(0,1.5)*e['fg'][:,None,None]
    if kind=='presence':
        # Positive support only reinforces locally competitive queries.
        margin=s-s.amax(0,keepdim=True)
        gain=.013*(z-.5).clamp(0,2.5)*torch.sigmoid((margin+.020)/.010)
        return s + gain - .024*(.6-support).clamp(0,1.5)*e['fg'][:,None,None]
    raise KeyError(kind)


def recover(labels,scores,p,e,kind):
    if not p['th']:
        return labels
    # Only recover a rejected foreground winner; never displace another class.
    vals,ids=scores.topk(2,dim=0)
    target=p['q'][ids[0]]
    odds=(vals[0]-vals[1])*40
    if kind=='gap':
        allow=odds>.50
    elif kind=='adaptive':
        sal=e['strength'].flatten()[ids[0]]
        allow=(odds>.18)&(sal>.8)
    elif kind=='coherence':
        # A class should occupy a coherent neighborhood, even when the absolute
        # probability is small because the vocabulary contains many distractors.
        t=target[None,None].float()
        same=(F.max_pool2d(t,9,1,4)==-F.max_pool2d(-t,9,1,4))[0,0]
        sal=e['strength'].flatten()[ids[0]]
        allow=(odds>.12)&same&(sal>.35)
    elif kind=='ratio':
        peak=e['spatial'].flatten()[ids[0]]
        best=(scores*40).softmax(0).amax(0)
        allow=(best>.5*peak)&(odds>.12)&(e['strength'].flatten()[ids[0]]>.30)
    else:
        raise KeyError(kind)
    return torch.where((labels==0)&(target!=0)&allow,target,labels)


def regions(p,mode):
    # A proposal must compete against the dense votes and the strongest local rival.
    q=p['q']
    gains=torch.zeros_like(p['base'])
    if not p['labels']:
        return gains
    views=p['views']
    region=standard(views.mean(1))
    x=p['base'].flatten(1)
    masks=p['masks'].flatten(1).float()
    dense=standard((masks @ x.T)/masks.sum(1,keepdim=True).clamp_min(1))
    score=region+.45*dense
    if mode=='contrast':
        score=score+.4*standard(views[:,1]-views[:,0])
    if mode=='dense':
        score=dense
    for i,label in enumerate(p['labels']):
        mask=p['masks'][i]
        support=score[i]
        best=support.argmax()
        win=q[best]
        delta=support[best]-support[q==label].max()
        weight=p['weights'][i]
        if mode=='confirm':
            if win!=label:
                continue
        elif win!=label and (delta<.65 or q[views[i,0].argmax()]!=win or q[views[i,1].argmax()]!=win):
            continue
        # Never promote a background alias across a whole mask.
        if p['th'] and win==0:
            continue
        bonus=min(.060, .035*weight+.012*float(delta))
        gains[best]=torch.maximum(gains[best],mask.float()*bonus)
    return gains


def screen(p):
    q,th=p['q'],p['th']
    dec=lambda x: decision(x,q,th)
    e=evidence(p)
    yield 'B0',dec(p['base'])
    c=dec(p['refined'])
    yield 'C',c
    for k in ['cls','consensus','reject','presence']:
        s=semantic(p,e,k)
        yield k,dec(s)
        if th:
            yield k+'_ratio',recover(dec(s),s,p,e,'ratio')
    if th:
        for k in ['gap','adaptive','coherence','ratio']:
            yield k,recover(c,p['refined'],p,e,k)
    for k in ['confirm','verify','contrast','dense']:
        yield k,dec(p['refined']+regions(p,k))
