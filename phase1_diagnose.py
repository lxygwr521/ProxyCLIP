"""Phase 1: paired diagnostics; GT is used only in metrics and named oracles."""
import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules

from multigranular_segmentor import MultigranularProxyCLIP, native_cls
from proxyclip_multigranular import PATCH, PatchGrid, WindowEvidence, guide, region_residual
from proxyclip_refine import (CONFIDENCE, _select_best_mask, bidirectional_fusion,
                              decode_prompts, select_prompts, summarize_queries)

ROOTS = {'voc21': '/hy-tmp/VOCdevkit/VOC2012', 'ade20k': '/hy-tmp/ADEChallengeData2016'}


def resize(x, size):
    return F.interpolate(x[None], size, mode='bilinear', align_corners=False)[0]


def boundaries(gt, valid):
    # VOC uses void strips between objects. Include valid pixels near those strips.
    edge = np.zeros_like(valid)
    for axis in (0, 1):
        a, b = [slice(None)] * 2, [slice(None)] * 2
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        diff = gt[tuple(a)] != gt[tuple(b)]
        edge[tuple(a)] |= diff
        edge[tuple(b)] |= diff
    radius = max(1, round(.01 * math.hypot(*gt.shape)))
    return cv2.dilate(edge.astype('uint8'), np.ones((2*radius+1,)*2, 'uint8')).astype(bool) & valid


def counts(x, n):
    return np.bincount(x, minlength=n)


def metrics(cm):
    hit = cm.diagonal()
    total, pred = cm.sum(1), cm.sum(0)
    def ratio(x, y):
        return np.divide(100.*x, y, out=np.full_like(x, np.nan, dtype=float), where=y>0)
    iou, recall = ratio(hit, total+pred-hit), ratio(hit, total)
    return dict(mIoU=float(np.nanmean(iou)), mAcc=float(np.nanmean(recall)),
                aAcc=float(100*hit.sum()/total.sum())), (iou, recall, ratio(hit, pred))


class Study:
    def __init__(self, model, out, classes):
        self.m, self.out, self.names = model, out, classes
        self.n = len(classes)
        assert self.n == model.num_classes
        self.q = model.query_idx
        self.foreground = self.q != 0 if model.background_idx == 0 else torch.ones_like(self.q, dtype=torch.bool)
        self.cm = defaultdict(lambda: np.zeros((self.n, self.n), np.int64))
        self.stats = defaultdict(Counter)
        self.top = defaultdict(lambda: np.zeros((4, self.n), np.int64))
        self.cover = defaultdict(lambda: np.zeros((2, self.n), np.int64))
        self.done = 0
        self.since = time.monotonic()

    def evidence(self, raw, image, ev, cnt):
        m = self.m
        visual = m.clip.visual
        full = F.interpolate(image[None].float(), visual.image_size, mode='bicubic', align_corners=False, antialias=True)
        g = F.normalize(native_cls(visual, full.half())[0].float(), dim=0) @ m.query_features.float().T
        return guide(raw, self.foreground, g, ev.local_sum/cnt, ev.peak_window, m.guidance)

    def coverage(self, key, active, evidence, present, pixels):
        scores = evidence.new_full((self.n,), -torch.inf)
        scores.scatter_reduce_(0, self.q, evidence.masked_fill(~active, -torch.inf), reduce='amax')
        if key != 'A_gate':
            ids = scores.topk(min(self.m.transport.max_classes, self.n)).indices
            ids = ids[scores[ids].isfinite()]
        else:
            ids = scores.isfinite().nonzero().flatten()
        chosen = np.zeros(self.n, bool)
        chosen[ids.cpu().numpy()] = True
        eligible = present.copy()
        if self.m.background_idx == 0:
            eligible[0] = False
        both = chosen & eligible
        self.cover[key][0] += eligible
        self.cover[key][1] += both
        self.stats['D6_'+key].update(dict(selected=int(chosen.sum()), gt=int(eligible.sum()),
            hits=int(both.sum()), gt_pixels=int(pixels[eligible].sum()), covered_pixels=int(pixels[both].sum()),
            all_covered=int(np.array_equal(both, eligible))))

    def predict(self, logits, key=None):
        # Rank semantic classes after max pooling aliases. Threshold is applied only to the final prediction.
        m = self.m
        idx = self.q
        flat = logits.flatten(1)
        result = []
        for i in range(0, flat.shape[1], 65536):
            probs = (flat[:, i:i+65536]*m.logit_scale).softmax(0)
            if len(idx) != self.n:
                values = probs.new_zeros((self.n, probs.shape[1]))
                values.scatter_reduce_(0, idx[:, None].expand_as(probs), probs, reduce='amax')
                probs = values
            best, pred = probs.max(0)
            if key:
                gt = self.truth[i:i+probs.shape[1]]
                match = probs.topk(5, dim=0).indices == gt[None]
                for j,k in enumerate((1, 3, 5)):
                    hits = (pred == gt) if k == 1 else match[:k].any(0)
                    self.top_gpu[key][j].add_(torch.bincount(gt[hits], minlength=self.n))
                if m.prob_thd > 0:
                    lost = (best < m.prob_thd) & (gt == pred) & (gt != 0)
                    self.top_gpu[key][3].add_(torch.bincount(gt[lost], minlength=self.n))
            pred[best < m.prob_thd] = 0
            result.append(pred)
        return torch.cat(result).reshape(logits.shape[-2:]).cpu().numpy()

    def record(self, key, pred):
        valid, gt, edge = self.valid, self.gt, self.edge
        self.preds[key] = pred
        cm = counts(gt[valid]*self.n+pred[valid], self.n**2).reshape(self.n, self.n)
        self.cm[key] += cm
        errors = (pred != gt) & valid
        nb, ne = int(edge.sum()), int((edge & errors).sum())
        self.stats['D3_'+key].update(dict(boundary=nb, boundary_error=ne, interior=int(valid.sum())-nb,
                                          interior_error=int(errors.sum())-ne))
        self.row[key+'_errors'] = int(errors.sum())

    def transitions(self, before, after):
        x, y, g = self.preds[before], self.preds[after], self.gt
        change = (x != y) & self.valid
        stat = self.stats['D5_'+before+'_'+after]
        for name, mask in [('fixed', change & (y == g)), ('broken', change & (x == g)),
                           ('still_wrong', change & (x != g) & (y != g))]:
            val = int(mask.sum())
            self.row[before+'_'+after+'_'+name] = val
            stat[name] += val
            stat['boundary_'+name] += int((mask & self.edge).sum())

    def refinement(self, key, logits, dense, grid, image, meta):
        m, cfg = self.m, self.m.bi_amr
        args = (self.q, self.n, m.logit_scale, m.prob_thd, m.background_idx)
        stat = self.stats['D4_'+key]
        coarse = F.avg_pool2d(dense, PATCH, stride=PATCH, ceil_mode=True)
        pred, margin = summarize_queries(coarse, *args)
        prompts = select_prompts(pred.cpu().numpy(), margin.cpu().numpy(), grid, m.background_idx,
                                 m.sam2_max_regions, cfg.negative_points)
        stat['no_prompts'] += int(not prompts)
        stat['prompts'] += len(prompts)
        decoded = []
        if prompts:
            decoded = decode_prompts(m.sam2_refiner._predictor_for(logits.device), m._sam2_image(image, meta),
                                     prompts, m.sam2_batch_size, multimask=cfg.multimask)
        pred, margin = summarize_queries(logits, *args)
        actual = Counter()
        refined = bidirectional_fusion(logits, decoded, grid, self.q, pred, margin, cfg, actual)
        stat.update(actual)
        self.record(key, self.predict(refined))
        del refined
        # Keep deployment selection, gating and GT-dependent diagnostics separate.
        accepted = []
        for prompt, masks, qualities in decoded:
            region = grid.region_mask(torch.as_tensor(prompt.region, device=logits.device))
            choice = _select_best_mask(masks, qualities, region)
            if choice is None:
                stat['rejected_quality_or_empty'] += 1
                continue
            if choice[2] < cfg.min_iou:
                stat['rejected_overlap'] += 1
                continue
            mask, quality, iou = choice
            purity = float((mask & (pred == prompt.class_id) & (margin >= CONFIDENCE)).sum()/mask.sum())
            if cfg.purity_gate and purity < cfg.tau_purity:
                stat['rejected_purity'] += 1
                continue
            accepted.append((quality*purity, prompt.class_id, mask.cpu().numpy(), masks))
        assert len(accepted) == actual['accepted_masks']
        self.row[key+'_prompts'], self.row[key+'_accepted'] = len(prompts), len(accepted)
        self.oracles(key, accepted)

    def oracles(self, key, accepted):
        # Same accepted prompt IDs and overwrite order in all arms. GT selection
        # maximizes same-class IoU; GT classification maximizes mask pixel accuracy.
        base = self.preds['B0' if key == 'C' else 'AB']
        ctrl, sel, cls, joint = (base.copy() for _ in range(4))
        gt, valid = self.gt, self.valid
        stat = self.stats['oracle_'+key]
        for _, label, mask, masks in sorted(accepted, key=lambda a:a[0]):
            valid_mask = mask & valid
            if not valid_mask.any():
                stat['void_only'] += 1
                continue
            labels = counts(gt[valid_mask], self.n)
            majority = int(labels.argmax())
            target = gt == label
            def overlap(m):
                return (m & target).sum()/max(1, ((m | target) & valid).sum())
            best = max([mask]+[a > 0 for a in masks], key=overlap)
            stat['eligible'] += 1
            stat['wrong_majority'] += int(majority != label)
            stat['better_mask'] += int(not np.array_equal(best, mask))
            ctrl[mask] = label
            sel[best] = label
            cls[mask] = majority
            joint[best] = int(counts(gt[best & valid], self.n).argmax())
        for name, out in [('hard',ctrl), ('select',sel), ('classify',cls), ('joint',joint)]:
            self.record(key+'_'+name, out)

    def one(self, batch):
        m = self.m
        data = m.data_preprocessor(batch, training=False)
        sample = data['data_samples'][0]
        meta = sample.metainfo
        h,w = meta['img_shape'][:2]
        image = data['inputs'][0,:,:h,:w]
        size = tuple(meta['ori_shape'][:2])
        self.gt = sample.gt_sem_seg.data[0].long().cpu().numpy()
        assert self.gt.shape == size
        self.valid = self.gt != 255
        self.edge = boundaries(self.gt, self.valid)
        self.truth = torch.as_tensor(self.gt, device=image.device).flatten()
        self.top_gpu = defaultdict(lambda: torch.zeros((4,self.n), dtype=torch.long,device=image.device))
        pixels = counts(self.gt[self.valid], self.n)
        present = pixels > 0
        self.row = {'file':Path(meta['img_path']).name, 'valid':int(self.valid.sum())}
        self.preds = {}
        grid = PatchGrid((h,w), tuple((n+7)//8*8 for n in (h,w)), size)
        ev = WindowEvidence(image,grid,m.num_queries,True,True)
        raw,cnt = m._collect_windows(image,dict(meta,ori_shape=(h,w)),ev)
        assert torch.all(ev.count > 0)
        dino = ev.dino_sum/ev.count
        base = resize(raw,size)
        self.record('B0',self.predict(base,'B0'))
        allowed = torch.as_tensor(present,device=image.device)[self.q]
        if m.background_idx == 0:
            allowed |= self.q == 0
        self.record('category',self.predict(base.masked_fill(~allowed[:,None,None],-torch.inf)))
        self.refinement('C',base,resize(base,(h,w)),grid,image,meta)
        del base
        bscore = raw.flatten(1).amax(1)
        self.coverage('B',self.foreground,bscore,present,pixels)
        b = region_residual(raw,dino,self.q,self.n,self.foreground,bscore,m.transport,self.stats['B_transport'])
        self.record('B',self.predict(resize(b,size)))
        del b
        a,score,weak = self.evidence(raw,image,ev,cnt)
        self.record('A',self.predict(resize(a,size),'A'))
        active = self.foreground & ~weak
        for key in ('A_gate','AB'):
            self.coverage(key,active,score,present,pixels)
        ab = region_residual(a,dino,self.q,self.n,active,score,m.transport,self.stats['AB_transport'])
        del raw, a, ev, dino
        full = resize(ab,size)
        self.record('AB',self.predict(full,'AB'))
        self.refinement('ABC',full,ab,grid,image,meta)
        for x,y in [('B0','A'),('B0','B'),('A','AB'),('B0','C'),('AB','ABC'),('B0','ABC')]:
            self.transitions(x,y)
        for key,value in self.top_gpu.items():
            self.top[key] += value.cpu().numpy()
        self.done += 1
        return self.row

    def save(self, final=False):
        total = self.cm['B0'].sum(1)
        report = {'processed': self.done, 'complete': final, 'elapsed_seconds': round(time.monotonic()-self.since,2),
                  'classes': list(self.names), 'metrics':{}, 'topk':{}, 'counts':dict(self.stats)}
        for key,cm in self.cm.items():
            assert np.array_equal(cm.sum(1),total)
            report['metrics'][key],vals = metrics(cm)
            if final:
                np.savetxt(self.out/(key+'_confusion.csv'),cm,fmt='%d',delimiter=',',header=','.join(self.names),comments='')
                with (self.out/(key+'_class.csv')).open('w') as f:
                    writer = csv.writer(f)
                    writer.writerow(['class','gt','iou','recall','precision'])
                    writer.writerows(zip(self.names,total,*vals))
        for key,hits in self.top.items():
            report['topk'][key] = (100.*hits.sum(1)/total.sum()).tolist()
            if final:
                with (self.out/(key+'_ranking.csv')).open('w') as f:
                    writer = csv.writer(f)
                    writer.writerow(['class','gt','top1','top3','top5','lost_to_background'])
                    writer.writerows(zip(self.names,total,*hits))
        for key,hits in self.cover.items():
            if final:
                with (self.out/(key+'_coverage.csv')).open('w') as f:
                    writer = csv.writer(f)
                    writer.writerow(['class','gt_images','covered_images'])
                    writer.writerows(zip(self.names,*hits))
        temp = self.out/'progress.tmp'
        temp.write_text(json.dumps(report,indent=2))
        temp.replace(self.out/'summary.json')
        print(self.out.name,self.done,report['elapsed_seconds'], {k:round(v['mIoU'],3) for k,v in report['metrics'].items()},flush=True)


def run(args, name):
    out = Path(args.out)/name
    out.mkdir(parents=True,exist_ok=False)
    cfg = Config.fromfile('configs/cfg_'+name+'.py')
    cfg.test_dataloader.dataset.data_root = ROOTS[name]
    cfg.test_dataloader.num_workers = 2
    if args.limit:
        cfg.test_dataloader.dataset.indices = args.limit
    loader = Runner.build_dataloader(cfg.test_dataloader)
    options = dict(cfg.model)
    options.pop('type')
    model = MultigranularProxyCLIP(**options,use_mg_sg=True,use_uot_ra=True,use_bi_amr=True,
                                  sam2_checkpoint='checkpoints/sam2.1_hiera_tiny.pt').cuda().eval()
    study = Study(model,out,loader.dataset.metainfo['classes'])
    paths = [Path(s) for s in ('phase1_diagnose.py','proxyclip_segmentor.py','multigranular_segmentor.py',
                                'proxyclip_refine.py','proxyclip_multigranular.py',cfg.model.name_path,cfg.filename)]
    meta = dict(data=ROOTS[name], expected=len(loader.dataset), torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                cfg=options, guidance=vars(model.guidance), transport=vars(model.transport), bi=vars(model.bi_amr),
                sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (out/'settings.json').write_text(json.dumps(meta,indent=2))
    with (out/'images.jsonl').open('w') as f, torch.inference_mode():
        for batch in loader:
            f.write(json.dumps(study.one(batch))+'\n')
            if study.done == 1 or study.done % 50 == 0:
                f.flush()
                study.save()
    assert study.done == len(loader.dataset)
    study.save(True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--datasets',nargs='+',default=['voc21','ade20k'])
    params = parser.parse_args()
    register_all_modules()
    torch.backends.cudnn.benchmark = True
    for dataset in params.datasets:
        run(params,dataset)
