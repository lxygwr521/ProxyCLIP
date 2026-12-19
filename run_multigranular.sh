#!/usr/bin/env bash
# Run from ProxyCLIP: bash run_multigranular.sh voc21 /path/to/VOC2012 B0 A AB ABC
set -euo pipefail
dataset=${1:?expected dataset name, e.g. voc21, voc20 or ade20k}
root=${2:?expected dataset root}
shift 2
config="configs/cfg_$dataset.py"
[[ -f $config && -d $root ]] || { echo "Check $config and $root" >&2; exit 1; }
ckpt=${SAM2_CKPT:-checkpoints/sam2.1_hiera_tiny.pt}
if (( $# == 0 )); then set -- B0 CLS A AB C AB_inner ABC; fi
for group in "$@"; do
  a=False b=False c=False
  opts=()
  case "$group" in
    B0) ;;
    CLS) a=True; opts+=(model.mg_cfg.use_local=False) ;;
    A) a=True ;;
    A_nogate) a=True; opts+=(model.mg_cfg.use_gate=False) ;;
    B) b=True ;;
    AB) a=True; b=True ;;
    C) c=True ;;
    AC) a=True; c=True ;;
    BC) b=True; c=True ;;
    AB_inner) a=True; b=True; c=True; opts+=(model.bi_cfg.outer=False) ;;
    ABC) a=True; b=True; c=True ;;
    *) echo "Unknown ablation: $group" >&2; exit 2 ;;
  esac
  if [[ $c == True ]]; then
    [[ -s $ckpt ]] || { echo "Missing SAM2 checkpoint: $ckpt" >&2; exit 1; }
    opts+=("model.sam2_checkpoint=$ckpt")
  fi
  python eval_multigranular.py --config "$config" --work-dir "work_logs/multigranular/$dataset/$group" \
    --cfg-options "test_dataloader.dataset.data_root=$root" \
    "model.use_mg_sg=$a" "model.use_uot_ra=$b" "model.use_bi_amr=$c" "${opts[@]}"
done
