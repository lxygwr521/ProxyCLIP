"""Propose missed regions before background rejection, then require independent support."""
import torch
import torch.nn.functional as F
from proxyclip_refine import select_prompts, decode_prompts, _select_best_mask
from proxyclip_multigranular import PatchGrid
from phase2_evidence import resize,regional
from phase2_methods import standard


def missed(m,image,meta,p,z,rank,old,e,stats,geometry_only=False):
    h,w=image.shape[-2:]
    size=tuple(old.shape)
    grid=PatchGrid((h,w),tuple((n+7)//8*8 for n in (h,w)),size)
    q=p['q']
    coarse=F.avg_pool2d(resize(z,(h,w)),8,stride=8,ceil_mode=True)
    vals,idx=coarse.topk(2,dim=0)
    label=q[idx[0]]
    margin=((vals[0]-vals[1])*4).clamp(0,1)
    # A high relative margin within a region can survive a low absolute probability.
    prompts=select_prompts(label.cpu().numpy(),margin.cpu().numpy(),grid,0,16,True)
    decisions=(coarse*40).softmax(0).amax(0)
    query={int(q[i]):i for i in range(len(q)) if int(q[i])>0}
    options=[]
    for proposal in prompts:
        ids=torch.as_tensor(proposal.region,device=z.device)
        miss=float((decisions[ids]<m.prob_thd).float().mean())
        if miss<.18: continue
        strength=float(e['strength'][query[proposal.class_id]])
        value=miss*(float(ids.sum())**.4)*(1+max(0,strength))
        options.append((value,proposal))
    options.sort(key=lambda x:-x[0])
    prompts=[x[1] for x in options[:4]]
    stats['extra_prompts']+=len(prompts)
    if not prompts: return {}
    decoded=decode_prompts(m.sam2_refiner._predictor_for(z.device),m._sam2_image(image,meta),prompts,4,True)
    masks,queries,qualities=[],[],[]
    raw=q[z.argmax(0)]
    for prompt,masks3,quality in decoded:
        roi=grid.region_mask(torch.as_tensor(prompt.region,device=z.device))
        choice=_select_best_mask(masks3,quality,roi)
        if choice is None: continue
        mask,qual,iou=choice
        purity=float((raw[mask]==prompt.class_id).float().mean())
        if iou<.20 or qual<.65 or purity<.33:continue
        queries.append(query[prompt.class_id])
        masks.append(mask)
        qualities.append(min(1.,qual))
    stats['extra_geometry']+=len(masks)
    if not masks:return {}
    if geometry_only:
        gain=torch.zeros_like(z)
        for j,(mask,idx) in enumerate(zip(masks,queries)):
            gain[idx,mask]=gain[idx,mask].clamp_min(.045*qualities[j])
        return {'geometry':gain}
    view=regional(m,resize(image,size),masks)
    s=standard(view.mean(1))+.4*standard(view[:,1]-view[:,0])
    gains={key:torch.zeros_like(z) for key in ('geometry','verify','open')}
    for j,(mask,idx) in enumerate(zip(masks,queries)):
        y=q[idx]
        win=s[j].argmax()
        matched=idx==int(win) or idx==int(view[j,1].argmax())
        alt=int(win) if int(win)==int(view[j,0].argmax())==int(view[j,1].argmax()) and int(q[win])>0 else idx
        def boost(k,target):
            g=gains[k][target]
            g[mask]=g[mask].clamp_min(.045*qualities[j])
        boost('geometry',idx)
        if matched:
            boost('verify',idx)
            stats['extra_verified']+=1
        if matched or alt!=idx:
            boost('open',alt)
            stats['extra_relabel']+=int(alt!=idx)
    return gains
