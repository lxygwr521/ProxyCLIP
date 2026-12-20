# 第三阶段复跑说明

## 冻结口径

基于 lxygwr521/ProxyCLIP 的第二阶段版本 bddc622。保留仓库原始源码和权重，不更新参数。VOC21 与 ADE20K 按上一轮固定索引分为各 128 张筛选集、1,321 和 1,872 张留出集。留出仅表示本轮不根据这部分结果继续调参，因前两轮已报告过全量，不能当成外部测试。phase3_transfer.py 在 VOC2012 官方 train 1,464 张上只推理、无梯度，确认与 val 无同名或字节完全一致的 JPEG，仍是同域数据。不得将 train 与 val 混报。

原始输入目录由 phase2_evidence.ROOTS 决定，默认 /hy-tmp/VOCdevkit/VOC2012 和 /hy-tmp/ADEChallengeData2016。需要 CLIP、DINO 缓存和 checkpoints/sam2.1_hiera_tiny.pt。完整数据包保留本次运行脚本。复跑时把 frozen 和 tools 下的 Python 文件放在原项目根目录，在新输出目录运行，保留第二阶段结果可额外复核。若仓库无 work_logs/phase2/validation，报告自动跳过对应历史对照。

## VOC21

- confirm 与 relabel：把第二阶段原 C 后的区域验证按是否与原提示标签一致拆成两路。每个查询两路取逐像素最大值重构 both，筛选阶段对比旧实现断言相等；统计的是被加分的掩码，不表示全部像素发生改判。
- phase2：完整第二阶段跨视野融合、类别支持惩罚和条件背景回退。no_bias 仅去掉跨视野支持惩罚。rank_agree、view_agree、union、reclaim、adaptive、strict、mask_vote 为低成本选择性放行对照，不追加 SAM2 提示。dev_voc 记录早期探索，正式筛选结果采用后续 dev_proposal，二者图片相同，不重复计样本。
- add_geometry：在无支持惩罚的融合得分上，先于背景阈值取候选区域。按原始 top1-top2 查询间隔乘 4 估计置信度；沿用连通域及正负点筛选。若区域中有至少 18% 的位置低于官方 0.2 概率阈值，按低置信占比、面积的 0.4 次方和类别证据排序，每图最多追加 4 个提示。该阶段独立重提，可能与旧提示重叠，不把每个区域都当成新物体。候选优选沿用质量与粗区域重叠乘积；要求重叠 ≥0.20、质量 ≥0.65、阈值前同类支持比例 ≥0.33。对原提示类加 0.045 × 截断质量分，重叠取最大。这里的“几何”仍包含局部同类支持检查，区别是无额外区域 CLIP 审核。
- add_verify：几何通过后，要求原提示类在区域对比分数或背景衰减视图中排名第一。add_open 允许两视图与对比分数一致时提升替代前景。only_bg_* 限制只覆盖上轮预测为背景的像素。unbiased_verify 在 no_bias 上加语义审核补提。所有预测均无 GT 输入。
- 采用 128 张筛选图上最佳 add_geometry 为主候选。其余多组是并行探索，未针对多重比较校正。额外划分在 VOC 标准留出结果出来前锁定同一批规则。

## ADE20K

- phase2 是人工词义消歧＋C。fixed_C 只恢复空格＋C。自动路径不读取 SENSE 映射，人工分支只为对照。保留原 C 的提示和掩码修正，避免换词和提示位置一起变化。
- 按标准标签与仓库 configs/cls_ade20k847.txt 中的首词精确匹配。合并同一首词的候选，剔除与其他目标标签相同者，得到 81 类的 186 个候选（reports/lexicon.csv）。文本权重为 softmax((自身文本相似度−0.5×最大竞争类相似度)/0.10)，加权后对原型归一化。无别名时保持标准原型。phrase 对照尽量选多词表述。
- alias_static 以 0.5 固定混合标准和候选得分。alias_auto 使用 42×42 网格最强 16 个位置均值减整图均值表示空间集中度，将两路集中度差除 0.01 加 2×(原型余弦相似度−0.75)，经 sigmoid 限制在 [0.1,0.9]，得到每图每类候选权重。
- alias_prior 在 alias_auto 上叠加原图 CLS 先验，偏置为 0.2×[类别 CLS−图内类别均值−0.75×max(0,0.20−类别 CLS)]。fixed_prior 保留相同先验但不加别名。自动同义词路线使用附加的公开类别词表；它是无训练、无需逐类手改的路线，不能声称完全不使用额外词汇。筛选按标准 mIoU 优先，真值出现类均值辅助复核，自动分支锁定 alias_prior。

## 复跑命令

第三阶段脚本已包含在仓库根目录。使用 [前两阶段说明](METHODS.md) 中的依赖与模型权重，在仓库根目录运行。脚本均为单 GPU。完整复跑需要使用新的输出目录，避免覆盖历史结果。VOC 额外划分还需要 VOC2012 的 ImageSets/Segmentation/train.txt 及其对应图片和标注。

~~~bash
conda activate ProxyCLIP
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
# 轻量单方案入口，各自指定新的输出路径
python phase3_single.py --method add_geometry_reuse --out work_logs/check_geometry
python phase3_single.py --method add_verify_reuse --out work_logs/check_verify
python phase3_ade_single.py --out work_logs/check_auto
# ADE 用 --static 固定混合，--no-prior 关闭图像先验。
# 完整配对验证与汇总
RUN=work_logs/phase3
mkdir -p "$RUN/frozen"
cp phase3_run.py phase3_auto.py phase3_proposals.py phase3_transfer.py "$RUN/frozen/"
python phase3_run.py --datasets voc21 --dev --out "$RUN/dev_proposal"
python phase3_run.py --datasets voc21 --out "$RUN/holdout_voc"
python phase3_run.py --datasets ade20k --dev --out "$RUN/dev_ade"
python phase3_run.py --datasets ade20k --out "$RUN/holdout_ade"
python phase3_transfer.py --out "$RUN/transfer"
python phase3_summary.py voc21 ade20k transfer
python phase3_effects.py voc21 ade20k transfer
python phase3_lexicon.py
python phase3_ontology.py
python phase3_single.py --bench --limit 68 --warmup 4 --out "$RUN/bench"
~~~

- 正式统计用 dev_proposal 和 holdout_voc，dev_voc 是第一轮探索，不并入计分。各子目录下 summary.json 包含方法分数、文件哈希和计数，counts.npz 每组为 [图, 类, 3]，最后一维依次是交集、真值和预测像素数；files.jsonl 记录原图编号与文件名。reports 下 images.csv 各方法列为逐图正确像素数，classes.csv 是逐类 IoU。其他工具及单组入口不改变冻结版。
- 可在没有第二阶段统计的副本运行主实验，汇总时不会输出 ABC_old 和历史对照误差。若存在 work_logs/phase2/validation，需保持原先的类别与图片顺序。
