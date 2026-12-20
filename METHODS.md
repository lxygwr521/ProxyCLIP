# ProxyCLIP 第一阶段诊断与第二阶段实验复跑说明

从仓库根目录运行。使用 requirements_multigranular.txt 对应的 CUDA 环境，准备 OpenAI CLIP ViT-B/16、DINO ViT-B/8 和 checkpoints/sam2.1_hiera_tiny.pt。检查 phase1_diagnose.py 和 phase2_evidence.py 的 ROOTS：默认 VOC 为 /hy-tmp/VOCdevkit/VOC2012，ADE20K 为 /hy-tmp/ADEChallengeData2016。输出目录应当是新目录。

## 第一阶段：错误来源与 Oracle 对照

~~~bash
conda activate ProxyCLIP
export OMP_NUM_THREADS=3
python phase1_diagnose.py --out work_logs/phase1/full
python phase1_threshold.py --out work_logs/phase1/full/voc_threshold
python phase1_report.py work_logs/phase1/full voc21 ade20k
python phase1_paired.py work_logs/phase1/full/voc21 work_logs/phase1/full/ade20k
python phase1_cases.py work_logs/phase1/full/voc21 work_logs/phase1/full/ade20k
~~~

Oracle 使用真实标注，仅用于定位错误。可选的 phase1_area.py 还需要先按 MULTIGRANULAR.md 生成对应数据集的历史 CLS 日志和 B0、A、B、AB、C、ABC 的 results.txt。生成面积分组后再运行 phase1_compare.py。第二阶段的正式验证不需要先执行第一阶段。

## 数据与分组

- 使用 /root/ProxyCLIP，原版 ProxyCLIP、CLIP ViT-B/16、DINO ViT-B/8、SAM2.1 Tiny，输入与第一阶段保持一致。VOC21 使用显式背景和原阈值 0.2，ADE20K 忽略 255，0 是有效类别。主模型没有训练、更新权重或使用真值推理。
- 在两个验证集上分别使用 NumPy default_rng(20261220) 对原加载顺序做随机排列。取前 128 个索引排序后作筛选，其余索引排序后作本轮留出。验证重算全部图像，报告留出与全量；全量纳入筛选样本。此前已查看第一阶段两个全量验证集的汇总与典型错误，因此本轮不是完全未见过的外部测试。
- 所有方法共享原始窗口特征。按组汇总逐图每类 [交集、真值面积、预测面积] 再计算 mIoU，联合面积为 0 的类跳过；筛选集另检查固定真值存在类。区域和文本原型的构建不读取单图真值。记录在各目录 image_counts.npz、metrics.json 和 index.jsonl。验证前冻结 8 份程序并保存校验和。独立单方案工具不参与候选选择。
- 分阶段筛选：screen 为原有 C 上的图像级证据、区域验证和回退，compare 为仅用筛选图模型分数的无标签校准，scale 为文本空格修复和整图/滑窗稠密融合，text 为多种文本原型。不同筛选轮次的相同简写只在各自脚本内定义，以 validation 为正式复核口径。校准不参与最终主方案。

## VOC21：多视野一致性与条件回退

1. C 保留现有 SAM2 点提示、多掩码、纯度与双向修正，记修正量为 C 减 B0。B0 的逐窗 logits 与 336×336 整图分割按 0.65 和 0.35 融合，再加回该修正量。
2. 将两个视野的得分分别池化到 42×42，softmax 后计算每类最强 12 个位置的平均概率。对两路取几何平均，除以图内最大值后下限截为 0.01。仅对前景查询加入 0.008 倍其对数，即减弱缺少跨视野支持的类别。该项只抑制，不广播正向全图偏置。
3. 同一批原 C 接受的掩码，分别使用带 16% 上下文的外接框、框内背景衰减到 15% 的视图。标准化区域分数、掩码内稠密均值及两视图差分以 1、0.45、0.4 加权。改类要求两视图一致且有足够优势；确认或改类仅对胜出前景在掩码内有界加分，同一查询重叠取最大值。不是硬回填，也没有替换 SAM2 的初始提示。
4. 对原本判背景、但前景查询胜出的像素，要求 9×9 邻域类别一致、前两查询分差乘 40 大于 0.12，以及图像、窗口、空间证据的加权标准分大于 0.35。仅放行满足条件的位置，不按特定类名特判。
5. C_recover、C_region 分别为 C 加回退、区域验证，C_both 同时加入；mix_both 再加入整图稠密融合；mix_support 只有双视野与支持抑制及 C；mix_recover 是最终方案去区域验证。proposed 为筛选后锁定的组合。no_threshold 和 C_no_threshold 是直接取消背景阈值的对照。

## ADE20K：文本语义消歧

- fixed 将连写词恢复为 MMSeg 元数据中的标准空格；specific 另按 phase2_text.py 的 SENSE 常量替换部分歧义词。两者都保留原类别编号。文本编码的批量和归一化精度与单词逐个编码略有差异。specific 采用手工词义消歧，不能归为与词表无关的通用算法创新。
- fixed_C / specific_C = 对应的文本稠密得分 + 原 C 相对 B0 的修正量。原 SAM2 提示和掩码未因文本改变而重算。specific_C 是本轮锁定的 proposed，specific_region 额外测试原词表区域验证；ABC 是第一阶段原始三模块全开复跑。两套数据集采用不同方案，不声称跨数据集统一超参。

## 第二阶段：单方案与完整验证

在原项目下启用 ProxyCLIP 环境，所有输出指定新目录，避免覆盖已有结果。运行目录需包含 phase2_evidence.py 等依赖脚本。

~~~bash
conda activate ProxyCLIP
export OMP_NUM_THREADS=3
python phase2_single.py voc21 --out work_logs/recheck_voc21
python phase2_single.py ade20k --out work_logs/recheck_ade20k
# VOC21 单独消融：--no-verify --no-recover --no-cross --no-support 按需追加
# ADE20K 空格修复对照（含 C）：--method fixed；两套原精修：--method C
# 保存源码以便报告校验；VOC20 复用 VOC21 的图片清单，须在其后运行。
mkdir -p work_logs/recheck/frozen
cp phase2_*.py work_logs/recheck/frozen/
python phase2_validate.py --out work_logs/recheck/validation
python phase2_voc20.py --out work_logs/recheck/validation
python phase2_report.py --root work_logs/recheck voc21 voc20 ade20k
~~~

VOC20 与 VOC21 共用同一批图片，按前景类评测，不使用背景回退。报告位于 work_logs/recheck/validation 下各数据集的 report.md。上述正式验证不依赖筛选缓存。phase2_audit.py、phase2_strata.py 和 phase2_discovery.py 针对原实验目录 work_logs/phase2 的特定中间产物，不能仅凭一次单方案推理生成；仓库不包含实验日志、权重和数据集。
