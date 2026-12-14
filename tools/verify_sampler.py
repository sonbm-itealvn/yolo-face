"""Verify the 50/30/20 mixed domain sampler, zero eval leakage, and visual batch outputs.

Usage (full dataloader + visual check on training machine):
    python tools/verify_sampler.py ^
        --data data/mixed_lowlight.yaml ^
        --hyp data/hyp.lowlight.yaml ^
        --batch-size 32 ^
        --num-batches 100 ^
        --save-dir runs/verify_sampler

Usage (sampler ratio check only, without loading images):
    python tools/verify_sampler.py --dry-run --wider-count 12880 --coco-count 12000 --dark-count 5000
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.lowlight import DomainMixSampler, resolve_mode_weights


def summarize_schedule(schedule, batch_size: int, num_batches: int, img_files=None, forbidden_roots=()):
    """Compute mode proportions across the requested number of batches and check leakage."""
    limit = min(len(schedule), batch_size * num_batches)
    subset = schedule[:limit]
    counts = Counter(mode for _, mode in subset)
    total = len(subset)
    if total == 0:
        raise ValueError('Sampler yielded 0 samples.')

    well_lit = counts['welllit_wider'] + counts['welllit_coco']
    synth = counts['synth_lowlight']
    real_dark = counts['real_dark']

    ratios = {
        'welllit_total': well_lit / total,
        'welllit_wider': counts['welllit_wider'] / total,
        'welllit_coco': counts['welllit_coco'] / total,
        'synth_lowlight': synth / total,
        'real_dark': real_dark / total,
    }

    leaked = []
    if img_files is not None and forbidden_roots:
        norm_forbidden = [str(Path(r).resolve()).replace('\\', '/').lower() for r in forbidden_roots]
        for idx, _ in subset:
            p_norm = str(Path(img_files[idx]).resolve()).replace('\\', '/').lower()
            if any(p_norm.startswith(f) for f in norm_forbidden):
                leaked.append(img_files[idx])

    return counts, ratios, total, leaked


def run_dry_check(args):
    """Test DomainMixSampler proportions on synthetic pool sizes without PyTorch/images."""
    pools = {
        'wider': list(range(0, args.wider_count)),
        'coco': list(range(args.wider_count, args.wider_count + args.coco_count)),
        'dark': list(range(args.wider_count + args.coco_count, args.wider_count + args.coco_count + args.dark_count)),
        'other': [],
    }
    total_pool = args.wider_count + args.coco_count + args.dark_count
    hyp = {
        'welllit_wider_share': args.welllit_wider,
        'welllit_coco_share': args.welllit_coco,
        'synth_wider_share': args.synth_wider,
        'real_dark_share': args.real_dark,
    }
    sampler = DomainMixSampler(pools, hyp, num_samples=max(total_pool, args.batch_size * args.num_batches))
    schedule = sampler.build_schedule()
    counts, ratios, total, _ = summarize_schedule(schedule, args.batch_size, args.num_batches)
    expected = resolve_mode_weights(pools, hyp)

    print('=== Dry-Run Sampler Ratio Verification ===')
    print(f'Batches checked : {args.num_batches} (batch_size={args.batch_size}, total={total} samples)')
    print(
        f"Well-lit total  : {ratios['welllit_total']:.4f} "
        f"(wider={ratios['welllit_wider']:.4f}, coco={ratios['welllit_coco']:.4f}, count={counts['welllit_wider'] + counts['welllit_coco']})"
    )
    print(f"Synth low-light : {ratios['synth_lowlight']:.4f} (count={counts['synth_lowlight']})")
    print(f"Real dark       : {ratios['real_dark']:.4f} (count={counts['real_dark']})")

    tol = args.tol
    exp_well = expected.get('welllit_wider', 0.0) + expected.get('welllit_coco', 0.0)
    assert abs(ratios['welllit_total'] - exp_well) <= tol, f'Well-lit ratio out of tolerance: {ratios["welllit_total"]}'
    assert abs(ratios['synth_lowlight'] - expected.get('synth_lowlight', 0.0)) <= tol, 'Synth ratio out of tolerance'
    assert abs(ratios['real_dark'] - expected.get('real_dark', 0.0)) <= tol, 'Real dark ratio out of tolerance'
    print(f'Status          : PASS (within +/- {tol:.2%} tolerance)')


def run_full_check(args):
    """Run full dataloader check on real YAML datasets and save sample batch previews."""
    import yaml
    from utils.face_datasets import create_dataloader
    from utils.plots import plot_images

    with open(args.data, 'r', encoding='utf-8') as f:
        data_dict = yaml.safe_load(f)
    with open(args.hyp, 'r', encoding='utf-8') as f:
        hyp = yaml.safe_load(f)

    opt = SimpleNamespace(single_cls=True)
    dataloader, dataset = create_dataloader(
        data_dict['train'],
        args.img_size,
        args.batch_size,
        32,
        opt,
        hyp=hyp,
        augment=True,
        cache=False,
        workers=args.workers,
    )

    if not isinstance(dataloader.sampler, DomainMixSampler):
        raise RuntimeError('Expected DomainMixSampler when lowlight_mix is enabled in hyp.')

    schedule = dataloader.sampler.build_schedule()
    forbidden = list(args.eval)
    if data_dict.get('val'):
        val_entries = data_dict['val'] if isinstance(data_dict['val'], list) else [data_dict['val']]
        forbidden.extend(val_entries)

    counts, ratios, total, leaked = summarize_schedule(
        schedule,
        args.batch_size,
        args.num_batches,
        img_files=dataset.img_files,
        forbidden_roots=forbidden,
    )

    print('=== Full Dataloader Sampler Verification ===')
    pool_sizes = {k: len(v) for k, v in dataset.domain_pools.items()}
    print(f'Pool sizes      : {pool_sizes}')
    print(f'Batches checked : {min(args.num_batches, len(schedule) // args.batch_size)} ({total} samples)')
    print(f"Well-lit (50%)  : {ratios['welllit_total']:.4f} (wider={ratios['welllit_wider']:.4f}, coco={ratios['welllit_coco']:.4f})")
    print(f"Synth 10lux (30%): {ratios['synth_lowlight']:.4f} (count={counts['synth_lowlight']})")
    print(f"Real dark (20%) : {ratios['real_dark']:.4f} (count={counts['real_dark']})")
    print(f'Eval leakage    : {len(leaked)} forbidden images sampled')
    if leaked:
        raise RuntimeError(f'Leakage detected in sampled training batches! Example: {leaked[0]}')

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    for b_idx, (imgs, targets, paths, _) in enumerate(dataloader):
        if b_idx >= args.save_batches:
            break
        out_img = save_dir / f'verify_batch{b_idx}.jpg'
        plot_images(imgs, targets, paths, fname=out_img)
        print(f'Saved batch preview: {out_img} (mean pixel={imgs.float().mean().item():.2f}/255)')


def main():
    parser = argparse.ArgumentParser(description='Verify 50/30/20 mixed low-light sampler.')
    parser.add_argument('--data', type=str, default='data/mixed_lowlight.yaml')
    parser.add_argument('--hyp', type=str, default='data/hyp.lowlight.yaml')
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-batches', type=int, default=100)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--save-batches', type=int, default=3)
    parser.add_argument('--save-dir', type=str, default='runs/verify_sampler')
    parser.add_argument('--eval', nargs='*', default=[], help='Extra eval dirs to assert zero overlap')
    parser.add_argument('--tol', type=float, default=0.02, help='Allowed ratio tolerance')
    parser.add_argument('--dry-run', action='store_true', help='Check sampler logic without loading images')
    parser.add_argument('--wider-count', type=int, default=12880)
    parser.add_argument('--coco-count', type=int, default=12000)
    parser.add_argument('--dark-count', type=int, default=5000)
    parser.add_argument('--welllit-wider', type=float, default=0.30)
    parser.add_argument('--welllit-coco', type=float, default=0.20)
    parser.add_argument('--synth-wider', type=float, default=0.30)
    parser.add_argument('--real-dark', type=float, default=0.20)
    args = parser.parse_args()

    if args.dry_run:
        run_dry_check(args)
    else:
        run_full_check(args)


if __name__ == '__main__':
    main()
