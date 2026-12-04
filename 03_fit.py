"""Fit the six-month comparison or score previously saved validation and test predictions."""
import argparse
import json
from pathlib import Path
import os
import subprocess
import sys

import pandas as pd

CODE = Path(__file__).resolve().parent / 'code'
sys.path.insert(0, str(CODE))
from analyse import CASE, KEY, NEW, ROLES


def fit(inputs, root, workers):
    exp = root/NEW
    work = exp/CASE
    for folder in (work/'zbiory', exp/'dane'/CASE/'zbiory'):
        folder.parent.mkdir(parents=True, exist_ok=True)
        if not folder.is_symlink():
            folder.symlink_to(os.path.relpath(inputs, folder.parent), target_is_directory=True)
        if folder.resolve(strict=True) != inputs:
            raise ValueError(f'Input directory differs from the previous run: {folder}')
    def run(script, *args):
        subprocess.run([sys.executable, CODE/script, *args], check=True)
    run('selekcja_lasso.py', '--zbiory', inputs, '--out', work/'selekcja_lasso', '--proby', '100', '--seed', '42')
    for script in ('uruchom_modele.py', 'uruchom_gru_odslon.py'):
        run(script, '--modele', work, '--wejscie', 'oba', '--procesy', str(workers), '--proby', '100', '--seed', '42')
    # Only validation losses enter the regime choice for the distributional networks.
    rows = []
    for path in sorted(work.glob('porownanie*/[pb]*/*/*/*/parametry.json')):
        role, source, method, mask = path.parts[-5:-1]
        params = json.loads(path.read_text())
        rows.append(dict(grupa=role, wariant=source, metoda=method, wejscie=mask,
                         badanie=CASE, proba='wszystkie', scenariusz='uzupelnione',
                         mae_log_walidacja=params['mae_log_walidacja'], indeks_proby=params['indeks_proby']))
    if len(rows) != 88:
        raise ValueError(f'Expected 88 original six-month fits, found {len(rows)}')
    register = exp/'porownanie_440'
    register.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(register/'metryki.csv', index=False)
    from concurrent.futures import ThreadPoolExecutor
    from analyse import SOURCES
    from direction_sequences import jobs
    for script, batch in [('direction_model.py', [(r,s) for r in ROLES for s in SOURCES]),
                          ('direction_sequences.py', jobs())]:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(lambda job: run(script, '--root', root, '--worker', *job), batch))


def score(root, out):
    from primary_results import comparison
    panels = {}
    for role in ROLES:
        folder = root/NEW/'dane'/CASE/'zbiory'/role
        panels[CASE, role] = {s: pd.read_csv(folder/s/'wynik.csv.gz', float_precision='round_trip')
                              .set_index(KEY, verify_integrity=True).sort_index() for s in ('walidacyjny', 'testowy')}
    catalog, scores, contrasts, entry, dated = comparison(root, panels)
    pairs = [(r, label, *values) for r, group in contrasts.items() for label, values in group.items()]
    limits = pd.DataFrame(pairs, columns=['role', 'contrast', 'estimate_EUR', 'lower_EUR', 'upper_EUR'])
    out.mkdir(parents=True, exist_ok=True)
    for name, df in [('primary-validation', catalog), ('primary-scores', scores), ('source-contrasts', limits),
                     ('source-by-entry', entry), ('source-entry-by-origin', dated)]:
        df.to_csv(out/f'{name}.csv', index=False)
    print(f'{len(catalog)} validation candidates scored. Tables written to {out}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path('private/prepared'))
    parser.add_argument('--run', type=Path, default=Path('private/refit'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--score-only', action='store_true', help='Reuse fits in --run.')
    parser.add_argument('--out', type=Path, default=Path('results/refit'))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Use at least one worker.')
    if not args.score_only:
        if not (args.inputs/'slownik_cech.csv').is_file():
            parser.error('Run 02_prepare.py or supply the frozen matrix directory with --inputs.')
        # The archived study is read through --score-only. New fits have their own directory.
        if (args.run/NEW/'dane/panel_cech.csv.gz').exists():
            parser.error('Choose a separate directory for the new fits.')
        fit(args.inputs.resolve(), args.run.resolve(), args.workers)
    score(args.run.resolve(), args.out)
