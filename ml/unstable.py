"""A labelled experiment: what makes training blow up, and what stops it. Same data, same network, only the settings differ.

python -m ml.unstable      -> results/instability.json
"""
import json, subprocess, sys
from pathlib import Path

EPOCHS, SEEDS = 30, (0, 1)
SETTINGS = {
    'fast, no protection': dict(lr=1.2e-2, warmup=0, clip=0),
    'fast, warm-up only': dict(lr=1.2e-2, warmup=200, clip=0),
    'fast, clipping only': dict(lr=1.2e-2, warmup=0, clip=1),
    'fast, both': dict(lr=1.2e-2, warmup=200, clip=1),
    'normal speed, no protection': dict(lr=2e-3, warmup=0, clip=0),
    'normal speed, both (used)': dict(lr=2e-3, warmup=200, clip=1),
}


def main():
    out = {}
    for k, (name, s) in enumerate(SETTINGS.items()):
        run = f'unstable-{k}'
        subprocess.run([sys.executable, '-m', 'ml.train', '--name', run, '--epochs', str(EPOCHS), '--every', '5', '--ema', '.98', '--seeds', *map(str, SEEDS),
                        *sum(([f'--{a}', str(v)] for a, v in s.items()), [])], check=True)
        logs = [json.loads(Path(f'runs/{run}/seed{i}/log.json').read_text()) for i in SEEDS]
        out[name] = dict(settings=s, seeds=[dict(first_epoch_loss=l[0]['loss'], highest_loss=max(e['worst'] for e in l), biggest_gradient=max(e['grad_max'] for e in l),
                                                 loss=[round(e['loss'], 5) for e in l], grad_max=[round(e['grad_max'], 3) for e in l],
                                                 final_wind_error=l[-1]['val_wind'], final_heat_error=l[-1]['val_heat']) for l in logs])
        Path('results/instability.json').write_text(json.dumps(out, indent=1))
        print(name, [(round(q['biggest_gradient'], 1), q['final_wind_error']) for q in out[name]['seeds']], flush=True)


if __name__ == '__main__':
    main()
