"""Text-side ablation, using project class lists, no annotation-dependent naming."""
import argparse
from pathlib import Path
import time
from collections import defaultdict
from contextlib import contextmanager
import torch
import torch.nn.functional as F
import numpy as np
from mmseg.utils import register_all_modules
from phase2_evidence import prepare, split, resize
from phase2_scale import text_bank
from phase2_eval import metric
from phase2_methods import decision
from multigranular_segmentor import starts
from prompts.imagenet_template import openai_imagenet_template


SCENE=('a photo of a {}.', 'a photo of the {}.', 'a close-up of the {}.', 'a {} in the scene.',
       'the {} in a photo.', 'a photo of part of a {}.', 'a photo of a small {}.', 'a {} in the background.')
# Resolve polysemous noun senses by their segmentation ontology, not image labels.
SENSE={'earth':'soil ground','blind':'window blinds','palm':'palm tree','base':'pedestal base',
       'screen':'projection screen','glass':'drinking glass','fan':'electric fan','washer':'washing machine',
       'television receiver':'television set','hood':'kitchen exhaust hood','trade name':'brand logo',
       'light':'light fixture','tank':'storage tank','pot':'flower pot','plant':'potted plant',
       'case':'display case','buffet':'sideboard cabinet','monitor':'computer monitor',
       'field':'grass field','step':'stair step','bar':'bar counter','seat':'public seating',
       'plaything':'toy','sconce':'wall lamp','land':'land surface','booth':'booth kiosk',
       'windowpane':'window','painting':'framed painting','minibike':'motorcycle',
       'ashcan':'trash can','apparel':'clothing','cradle':'baby cradle','food':'food on a plate',
       'bag':'handbag','box':'cardboard box','truck':'cargo truck','flag':'fabric flag'}


def embed(model,words,templates):
    result=[]
    for i in range(0,len(words),max(1,320//len(templates))):
        chunk=words[i:i+max(1,320//len(templates))]
        tokens=model.tokenizer([f(w) if callable(f) else f.format(w) for w in chunk for f in templates]).cuda()
        x=F.normalize(model.clip.encode_text(tokens).float(),dim=-1)
        result.append(F.normalize(x.reshape(len(chunk),len(templates),-1).mean(1),dim=-1))
    return torch.cat(result)


def banks(model,name,classes):
    fixed=text_bank(model,name,classes)
    if model.prob_thd:
        return {'fixed':fixed}
    words=[w.strip() for w in classes]
    syn={}
    for line in Path('configs/cls_ade20k847.txt').read_text().splitlines():
        key,*alts=line.strip().split(', ')
        syn.setdefault(key, [v for v in alts if v not in words][:2])
    phrases=[[w]+syn.get(w,[]) for w in words]
    names=sorted({w for group in phrases for w in group}|{SENSE.get(w,w) for w in words})
    embs=embed(model,names,SCENE)
    lookup=dict(zip(names,embs))
    scene=torch.stack([lookup[w] for w in words])
    alias=torch.stack([F.normalize(torch.stack([lookup[a] for a in group]).mean(0),dim=0) for group in phrases])
    sense=torch.stack([lookup[SENSE.get(w,w)] for w in words])
    specific=embed(model,[SENSE.get(w,w) for w in words],openai_imagenet_template)
    return dict(fixed=fixed,scene=scene.half(),alias=alias.half(),sense=sense.half(),specific=specific.half())


def project(model,image,size,vectors):
    # Replay the official per-window normalization, projection and overlap averaging.
    h,w=image.shape[-2:]
    crop,stride=model.slide_crop,model.slide_stride
    ys,xs=starts(h,crop,stride),starts(w,crop,stride)
    maps=[]
    count=image.new_zeros((h,w))
    for y in ys:
        for x in xs:
            region=image[:,y:y+crop,x:x+crop]
            height,width=region.shape[-2:]
            pad=model.compute_padsize(height,width,56)
            region=F.pad(region,pad) if any(pad) else region
            if not maps:
                maps=[image.new_zeros((len(v),h,w)) for v in vectors.values()]
            record=[]
            hook=model.clip.visual.register_forward_hook(lambda m,args,out: record.append(out[0]))
            try:
                model.forward_feature(region[None])
            finally:
                hook.remove()
            count[y:y+height,x:x+width]+=1
            for buf,bank in zip(maps,vectors.values()):
                feat=record[0]
                z=(feat @ bank.T).T.reshape(1,len(bank),region.shape[1]//8,region.shape[2]//8)
                z=F.interpolate(z,region.shape[-2:],mode='bilinear',align_corners=False)[0]
                buf[:,y:y+height,x:x+width]+=z[:,pad[2]:pad[2]+height,pad[0]:pad[0]+width]
            record.clear()
    return {k:resize(v/count,size) for k,v in zip(vectors,maps)}


def run(args):
    name='ade20k'
    indices=split(name)[0]
    model,loader=prepare(name,indices)
    out=args.out/name
    out.mkdir(parents=True,exist_ok=False)
    bank=banks(model,name,loader.dataset.metainfo['classes'])
    records=defaultdict(list)
    start=time.time()
    for j,batch in enumerate(loader):
        data=model.data_preprocessor(batch,training=False)
        sample=data['data_samples'][0]
        p=torch.load(args.cache/name/f'{indices[j]:05}.pt',map_location='cuda',weights_only=True)
        assert p['file']==Path(sample.img_path).name
        gt=p.pop('gt').cpu().numpy()
        valid=gt!=255
        truth=gt[valid]
        delta=p['refined'].to_dense()
        g=p['cls']
        prior=.20*(g-g.mean())-.20*(.20-g).clamp_min(0)
        x=project(model,data['inputs'][0],gt.shape,bank)
        x['official']=p['base']
        for k in ['scene','alias','sense','specific']:
            x['mix_'+k]=.5*(x[k]+x['fixed'])
        x['both']=.5*(x['alias']+x['specific'])
        for k,s in x.items():
            for suffix,z in [('',s),('_C',s+delta),('_G',s+delta+prior[:,None,None])]:
                v=z.argmax(0).byte().cpu().numpy()[valid]
                records[k+suffix].append(np.stack([np.bincount(t,minlength=model.num_classes) for t in (truth[v==truth],truth,v)],1).astype('int32'))
        del x,p,delta,z,s
        if j%32==0 or j+1==len(indices):
            print(name,j+1,round(time.time()-start,1),sorted([(round(metric(np.stack(v).sum(0))[0],3),k) for k,v in records.items()],reverse=True)[:5],flush=True)
    np.savez_compressed(out/'image_counts.npz',ids=indices,**{k:np.stack(v) for k,v in records.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cache',type=Path,default=Path('/hy-tmp/proxyclip_phase2'))
    args=parser.parse_args()
    register_all_modules()
    torch.backends.cudnn.benchmark=True
    with torch.inference_mode(): run(args)
