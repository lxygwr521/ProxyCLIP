"""Summarize a completed phase-1 dataset. No model, network or GPU required."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def pct(num, den):
    return f'{100*num/den:.2f}%' if den else 'NA'


def table(lines, headings, rows):
    lines.extend(['', '| ' + ' | '.join(headings) + ' |', '|' + '---|'*len(headings)])
    for row in rows:
        lines.append('| ' + ' | '.join(map(str,row)) + ' |')
    lines.append('')


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(root, name):
    path = root/name
    data = json.loads((path/'summary.json').read_text())
    meta = json.loads((path/'settings.json').read_text())
    n, metrics, stats = data['processed'], data['metrics'], data['counts']
    assert data['complete'] and n == meta['expected']
    samples = [json.loads(line) for line in (path/'images.jsonl').read_text().splitlines()]
    assert n == len(samples) == len(set(i['file'] for i in samples))
    labels = [s.strip() for s in data['classes']]
    valid = sum(i['valid'] for i in samples)
    cms = {}
    output = [f'# {name} 第一阶段：错误来源诊断', '',
              f'样本 {n:,} 张，有效像素 {valid:,}，忽略标签 255。GPU：{meta["gpu"]}，PyTorch：{meta["torch"]}。',
              '原始设置与源码 SHA-256 见 settings.json。所有组使用同一批图、同一次原版逐窗 PAM 结果。',
              'A=多粒度引导，B=区域 UOT，C=双向 SAM2 精修。Oracle 使用真值，只用于诊断，不能用于汇报模型性能。',
              '', '## 正常推理']
    for k, v in metrics.items():
        cm = np.loadtxt(path/(k+'_confusion.csv'),delimiter=',',skiprows=1,dtype=np.int64)
        cms[k] = cm
        assert cm.sum() == valid and cm.shape == (len(labels),len(labels))
        wrong = valid - int(cm.trace())
        assert wrong == sum(r[k+'_errors'] for r in samples)
        assert wrong == stats['D3_'+k]['boundary_error'] + stats['D3_'+k]['interior_error']
        total = cm.sum(0)+cm.sum(1)-cm.diagonal()
        iou = (cm.diagonal()[total>0]/total[total>0]).mean()*100
        assert abs(iou-v['mIoU']) < 1e-6
    base = metrics['B0']['mIoU']
    groups = ['B0','A','B','AB','C','ABC']
    table(output,['组','mIoU','相对 B0','mAcc','aAcc'],[
        (k, f"{metrics[k]['mIoU']:.3f}", f"{metrics[k]['mIoU']-base:+.3f}",
         f"{metrics[k]['mAcc']:.3f}", f"{metrics[k]['aAcc']:.3f}") for k in groups])
    output.extend(['## D1 混淆矩阵','', '行是真值、列是预测，完整计数见各组 *_confusion.csv。以下按误分像素数排序。'])
    rows=[]
    for k in ['B0','A','C','ABC']:
        cm = cms[k].copy()
        totals = cm.sum(1)
        np.fill_diagonal(cm,0)
        for idx in np.argsort(-cm.ravel())[:6]:
            i,j = divmod(int(idx),len(labels))
            rows.append((k,labels[i],labels[j],f'{cm[i,j]:,}',pct(cm[i,j],totals[i])))
    table(output,['组','真值','误判为','像素数','占该真值类'],rows)
    output.extend(['## D2 类别排名与阈值','',
      '先按官方规则合并同义查询，再按类别概率排名。Top-K 是背景阈值前的像素召回率。最后一列分母为该行全部 GT 像素。'])
    rows=[]
    for k in ['B0','A','AB']:
        ranking = read_csv(path/(k+'_ranking.csv'))
        for desc, idx in [('全图',range(len(labels))),('前景',range(1,len(labels))),('person',[labels.index('person')])]:
            if name!='voc21' and desc=='前景':
                continue
            def summed(col):
                return sum(int(ranking[i][col]) for i in idx)
            den = summed('gt')
            post = int(cms[k].diagonal()[list(idx)].sum())
            rows.append([k,desc]+[pct(summed(col),den) for col in ['top1','top3','top5']]+[pct(post,den),pct(summed('lost_to_background'),den)])
    table(output,['组','范围','Top-1','Top-3','Top-5','最终召回','正确但被阈值抑制'],rows)
    output.extend(['## D3 边界与内部','',
       '标注变化的四邻域两侧为边界种子（含 void 接口），按原图对角线 1% 四舍五入、至少 1 像素做方形膨胀。仅对有效像素计分。这是错误分布，不是 Boundary IoU。'])
    rows=[]
    for k in groups:
        s=stats['D3_'+k]
        rows.append((k,pct(s['boundary'],valid),pct(s['boundary_error'],s['boundary']),
                     pct(s['interior_error'],s['interior']),pct(s['boundary_error'],s['boundary_error']+s['interior_error'])))
    table(output,['组','边界像素占比','边界错误率','内部错误率','错误中边界占比'],rows)
    output.extend(['## D4 SAM2 逐级筛选','',
       '计数单位为提示区域。质量不足或空掩码、重叠不足、纯度不足三者按程序顺序互斥。候选生成前的置信度、面积和提示预算未纳入这三个拒绝原因。'])
    rows=[]
    for k in ['C','ABC']:
        s=stats['D4_'+k]
        values=[s.get(key,0) for key in ['rejected_quality_or_empty','rejected_overlap','rejected_purity','accepted_masks']]
        assert sum(values)==s['prompts']
        assert s['prompts']==sum(row[k+'_prompts'] for row in samples)
        rows.append([k,s['no_prompts'],s['prompts']]+values+[pct(values[-1],s['prompts'])])
    table(output,['组','无提示图','总提示','质量或空','重叠不足','纯度不足','接受','通过率'],rows)
    output.extend(['## D5 像素修正','', '仅统计有效像素；净纠正=错转对减对转错。错转其他错不改变 aAcc，但会影响逐类 IoU。'])
    rows=[]
    for src,dst in [('B0','A'),('B0','B'),('A','AB'),('B0','C'),('AB','ABC'),('B0','ABC')]:
        s=stats['D5_'+src+'_'+dst]
        net=s['fixed']-s['broken']
        assert net==int(cms[dst].trace()-cms[src].trace())
        boundary=s['boundary_fixed']-s['boundary_broken']
        assert boundary==stats['D3_'+src]['boundary_error']-stats['D3_'+dst]['boundary_error']
        rows.append([src+' → '+dst]+[f'{v:,}' for v in (s['fixed'],s['broken'],s['still_wrong'],net,boundary,net-boundary)])
    table(output,['组','错转对','对转错','错转其他错','净纠正','边界净纠正','内部净纠正'],rows)
    output.extend(['## D6 活跃类别覆盖','',
       'VOC21 排除背景，ADE20K 保留全部类别。类别召回按图像与 GT 类别对计，精确率分母是选中类别对。A_gate 是软惩罚前的非弱查询集合，A 并未删除弱类；B/AB 只对选中类回注残差。'])
    rows=[]
    for k in ['A_gate','B','AB']:
        s=stats['D6_'+k]
        rows.append((k,f"{s['selected']/n:.2f}",f"{s['gt']/n:.2f}",pct(s['hits'],s['gt']),pct(s['hits'],s['selected']),
                     pct(s['covered_pixels'],s['gt_pixels']),pct(s['all_covered'],n)))
    table(output,['阶段','每图入选','每图真实','类别召回','类别精确率','GT 像素覆盖','全部类覆盖图占比'],rows)
    output.extend(['## Oracle 对照（不得与实际性能混报）','',
      'category：仅保留图中出现的真值类及 VOC 显式背景，重新归一化后走原阈值。',
      '掩码实验固定通过正常门控的提示、按原质量乘纯度由低到高覆盖，按单一类别硬回填。hard 使用原掩码与原类别，是独立非 Oracle 对照；select 仅换成同提示三个候选中与目标类 GT IoU 最大的掩码；classify 仅换成掩码有效像素的 GT 多数类（含 VOC 背景）；joint 同时替换。',
      'GT IoU 按语义类而非实例计算。该诊断不召回漏发或被拒的提示，不是严格上界；硬回填和部署时软修正有别，选掩码和改类别的贡献须相对 hard 判断。'])
    rows=[]
    for key,ref in [('category','B0')]+[(k+'_'+arm,ref if arm=='hard' else k+'_hard')
        for k,ref in [('C','B0'),('ABC','AB')] for arm in ['hard','select','classify','joint']]:
        val=metrics[key]['mIoU']
        rows.append((key,f'{val:.3f}',ref,f"{val-metrics[ref]['mIoU']:+.3f}",f"{metrics[key]['aAcc']:.3f}"))
    table(output,['条件','mIoU','对照','差值','aAcc'],rows)
    for k in ['C','ABC']:
        s=stats['oracle_'+k]
        output.append(f"- {k}：有效掩码 {s['eligible']:,}，存在更高 GT IoU 候选 {pct(s['better_mask'],s['eligible'])}，GT 多数类不同 {pct(s['wrong_majority'],s['eligible'])}。")
    output.extend(['','## 复核样本','', '以下按每张图净纠正像素数排序，便于逐图查看。原始逐图统计见 images.jsonl。'])
    rows=[]
    for a,b in [('B0','A'),('B0','C'),('AB','ABC')]:
        def gain(row):
            return row[a+'_errors']-row[b+'_errors']
        ordered=sorted(samples,key=gain)
        rows.append((a+' → '+b,ordered[0]['file'],f'{gain(ordered[0]):,}',ordered[-1]['file'],f'{gain(ordered[-1]):,}'))
    table(output,['组','损失最大','净纠正','收益最大','净纠正'],rows)
    (path/'diagnosis.md').write_text('\n'.join(output)+'\n',encoding='utf-8')
    print(f'PASS: {name}, {n} distinct images, {valid} valid pixels, {len(cms)} confusion matrices')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('datasets',nargs='+')
    params=parser.parse_args()
    for dataset in params.datasets:
        summarize(params.root,dataset)
