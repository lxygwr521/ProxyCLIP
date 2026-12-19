# ProxyCLIP official baseline + multigranular ablations

Upstream: https://github.com/mc-lan/ProxyCLIP/tree/361e1734ab262db564eba59d1b5d9643a2134330

This distribution adds files only. All original repository files (including
proxyclip_segmentor.py, open_clip/transformer.py, eval.py and configs/) are
unchanged. In a git worktree verify this with:

    git diff --exit-code 361e1734ab262db564eba59d1b5d9643a2134330 --diff-filter=DMRTUXB

Use eval_multigranular.py for --cfg-options. Official eval.py remains available
with its original CLI. B0 strips the three switches and builds the upstream
ProxyCLIPSegmentation directly. For A/B/C, MultigranularProxyCLIP inherits the
original constructor, forward_slide, forward_feature and postprocess_result.
Short-lived hooks read the penultimate CLIP tokens and DINO features during
window inference. Only the final resize is deferred for A/B. The original
DINO code assumes square crops. The original DINO QKV hook is also unchanged.
The test suite compares zero-correction multi-window logits exactly on a small
ViT with deterministic DINO features, not pretrained benchmark performance.

The separate requirements_multigranular.txt describes the previous SAM2/CUDA
experiment environment. Keep one environment for both B0 and extensions.
The original requirements.txt is preserved for upstream reference.

Run in the existing Linux ProxyCLIP environment with cached OpenAI ViT-B/16,
DINO ViT-B/8 and, for C, the official SAM 2.1 Tiny package and checkpoint.
The archive includes source, configs, tokenizer and tests, not datasets or weights.

    cd /root/ProxyCLIP-official-mg
    python -m unittest discover -s tests -v
    export SAM2_CKPT=/root/ProxyCLIP/checkpoints/sam2.1_hiera_tiny.pt
    bash run_multigranular.sh voc21 /hy-tmp/VOCdevkit/VOC2012 B0 CLS A AB C AB_inner ABC
    bash run_multigranular.sh voc20 /hy-tmp/VOCdevkit/VOC2012 B0 A AB ABC
    bash run_multigranular.sh ade20k /hy-tmp/ADEChallengeData2016 B0 CLS A AB C AB_inner ABC

For a short smoke run before full validation, use the existing MMEngine dataset
indices option (positive integer = first N images). Keep smoke logs separate:

    python eval_multigranular.py --config configs/cfg_voc21.py --work-dir work_logs/smoke/ABC \
      --cfg-options test_dataloader.dataset.data_root=/hy-tmp/VOCdevkit/VOC2012 \
      test_dataloader.dataset.indices=8 model.use_mg_sg=True model.use_uot_ra=True \
      model.use_bi_amr=True "model.sam2_checkpoint=$SAM2_CKPT"

All new switches default to False. The old stitched PAM and legacy SAM2 plugins are not part of this worktree. Use dotted --cfg-options overrides for nested parameters.

| Group | Enabled | Comparison |
| --- | --- | --- |
| B0 | none | original sliding-window PAM |
| CLS | A, mg_cfg.use_local=False | global CLS and global-only gate |
| A | use_mg_sg | vs CLS: window evidence and joint gate |
| A_nogate | A, mg_cfg.use_gate=False | vs A: soft gate |
| B | use_uot_ra | UOT alone, active classes ranked by raw spatial maximum |
| AB | A+B | vs A: incremental transport effect |
| C | use_bi_amr | vs B0: standalone refinement |
| AC, BC | indicated pairs | pairwise ablations |
| AB_inner | A+B+C, bi_cfg.outer=False | vs ABC: outer ring effect |
| ABC | A+B+C | compare ABC - AB with C - B0 for interaction |

The defaults in Guidance, Transport and BiAMR are starting values, not tuned results.
MG-SG resizes the complete image to CLIP input size for one native CLS pass.
Window CLS shares the encoder prefix with PAM. The presence gate uses raw cosine
scores and the mean of the top 1% of pixels before fusion. Background aliases
are excluded from guidance and transport on datasets with explicit background.
UOT-RA uses spatially regularized spherical K-means on the DINO grid and
log-domain unbalanced Sinkhorn; fewer than two active classes skips the update.
Bi-AMR uses confident component prompts, IoU times SAM2 quality to select a mask,
and the fraction of confidently target-labelled mask pixels for purity. Its
negative_points, multimask, purity_gate, inner and outer switches live in bi_cfg.
The ring width is measured in stride-8 patches and scaled to original image size.

Check work_logs/multigranular/<dataset>/<group>/results.txt for the actual
switches, mIoU and single-GPU counters. Counts accumulate per image. Check prompts,
accepted_masks, inner_pixels, outer_pixels and changed_pixels to distinguish
rejected proposals from score changes that did not flip the predicted label.
Missing counts mean the corresponding operation was not reached. Use a single
GPU for dataset-wide counters. The standard IoUMetric is unchanged.
