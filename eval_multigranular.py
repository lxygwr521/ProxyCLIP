"""Evaluate an unmodified upstream config with optional multigranular plugins."""
import argparse
import os

from mmengine.config import Config, DictAction
from mmengine.runner import Runner

import custom_datasets
import proxyclip_segmentor


UPSTREAM = '361e1734ab262db564eba59d1b5d9643a2134330'
SWITCHES = ('use_mg_sg', 'use_uot_ra', 'use_bi_amr')


def configure(cfg, options):
    cfg.merge_from_dict(options or {})
    flags = {key: cfg.model.pop(key, False) for key in SWITCHES}
    if not all(isinstance(v, bool) for v in flags.values()):
        raise ValueError('Use True or False for each ablation switch')
    if cfg.model.type != 'ProxyCLIPSegmentation':
        raise ValueError('Expected the official ProxyCLIPSegmentation config')
    for key, switch in zip(('mg_cfg', 'uot_cfg', 'bi_cfg'), SWITCHES):
        if key in cfg.model and not flags[switch]:
            raise ValueError(f'{key} requires {switch}=True')
    if not flags['use_bi_amr'] and any(key.startswith('sam2_') for key in cfg.model):
        raise ValueError('SAM2 parameters require use_bi_amr=True')
    if any(flags.values()):
        import multigranular_segmentor
        cfg.model.update(type='MultigranularProxyCLIP', **flags)
    return flags


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    flags = configure(cfg, args.cfg_options)
    cfg.launcher = 'none'
    cfg.work_dir = args.work_dir
    runner = Runner.from_cfg(cfg)
    model = runner.model
    if not any(flags.values()) and type(model) is not proxyclip_segmentor.ProxyCLIPSegmentation:
        raise RuntimeError('B0 must construct the upstream segmentor')
    details = dict(upstream=UPSTREAM, model_type=type(model).__name__, **flags)
    for key in ('guidance', 'transport', 'bi_amr'):
        if getattr(model, key, None) is not None:
            details[key] = getattr(model, key)
    runner.logger.info('Ablation: %s', details)
    results = runner.test()
    details['ablation_stats'] = dict(getattr(model, 'ablation_stats', {}))
    runner.logger.info('Ablation counters: %s', details['ablation_stats'])
    with open(os.path.join(cfg.work_dir, 'results.txt'), 'a', encoding='utf-8') as output:
        print(os.path.basename(args.config), file=output)
        for key, value in {**details, **results}.items():
            print(f'{key}: {value}', file=output)


if __name__ == '__main__':
    main()
