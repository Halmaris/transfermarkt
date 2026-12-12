"""Run the four input comparisons on fictional players without any provider files."""
import argparse
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FILE = Path('data/synthetic.csv')
BASE = Path('results/demo')
SEED = 93
KEY = ['tm_id', 't']
PREP = runpy.run_path('02_prepare.py')


def generate():
    """Simulate a coherent chain of positive valuations with occasional carry-forwards."""
    rng = np.random.default_rng(SEED)
    dates = [f'{y}-{m}' for y in range(2022, 2026) for m in ('06-30', '12-31')] + ['2026-06-30']
    rows = []
    for i in range(1, 61):
        role = 'pole' if i <= 40 else 'bramka'
        age = int(rng.integers(17, 34))
        value = 10000 * int(rng.integers(10, 140))
        for j, (t, h) in enumerate(zip(dates, dates[1:])):
            ability = rng.normal()
            event = rng.normal()
            fresh = int(rng.random() < .81)
            change = .17 * ability + .12 * event - .035 * (age + j / 2 - 25) + rng.normal(0, .08)
            new = max(10000, round(value * np.exp(change) / 10000) * 10000) if fresh and abs(change) > .09 else value
            rows.append(dict(tm_id=i, role=role, t=t, h=h, tm_eur_t=value, tm_eur_h=new,
                             tm_wpis_w_polroczu_h=fresh, tm_wiek=age+j/2, tm_liga=f'L{i%3}',
                             tm_dni_od_wyceny=int(rng.integers(1, 190)), tm_wyceny_365=int(rng.integers(1, 5)),
                             fifa_overall=int(np.clip(70 + 9*ability, 25, 98)), sb_actions=round(30 + 6*event, 1),
                             contract_year_gap=int(rng.integers(1, 6)), national_team_level=rng.choice(['U21', 'A', 'none'])))
            value = new
    pd.DataFrame(rows).to_csv(FILE, index=False)


def prepare():
    """Attach simulated match and view histories, then use the study's enrichment step."""
    df = pd.read_csv(FILE)
    assert not df.duplicated(KEY).any() and (df[['tm_eur_t','tm_eur_h']] > 0).all().all()
    assert df.loc[df.tm_wpis_w_polroczu_h == 0, 'tm_eur_t'].equals(df.loc[df.tm_wpis_w_polroczu_h == 0, 'tm_eur_h'])
    df['y'] = np.log(df.tm_eur_h / df.tm_eur_t)
    df['split'] = np.select([df.t < '2024', df.t < '2025'], ['uczacy', 'walidacyjny'], default='testowy')
    df['tm_wycena_eur'] = df.tm_eur_t
    rng = np.random.default_rng(SEED + 1)
    raw = BASE / 'inputs'
    raw.mkdir(parents=True, exist_ok=True)
    daily = rng.poisson(5, size=(len(df), 112)).astype('float32')
    daily[::9, 4:9] = np.nan
    np.savez_compressed(raw/'daily.npz', views=daily, t=df.t.to_numpy('U10'), tm_id=df.tm_id.to_numpy('int64'))
    recent, earlier = daily[:, -28:], daily[:, :-28]
    df['wiki_en_odslony_dzien_28'] = np.nanmean(recent, 1)
    df['wiki_en_odslony_dzien_84_poprz'] = np.nanmean(earlier, 1)
    df['wiki_en_zmiana_log_28_84'] = np.log1p(df.wiki_en_odslony_dzien_28) - np.log1p(df.wiki_en_odslony_dzien_84_poprz)
    df['wiki_dni_z_odczytem_28'] = np.isfinite(recent).sum(1)
    df['wiki_dni_z_odczytem_84'] = np.isfinite(earlier).sum(1)
    df['contract_days_left'] = df.contract_year_gap * 365
    df['contract_day_precision'] = 1
    for col in set(PREP['FIELDS']) - set(df):
        df[col] = 0
    df[KEY + PREP['FIELDS']].to_csv(raw/'features.csv', index=False)
    df[PREP['OLD_CAPS']] = 0
    common = ['tm_wycena_eur', 'tm_wiek', 'tm_liga', 'tm_dni_od_wyceny', 'tm_wyceny_365', PREP['OLD_CAPS']]
    fields = common + ['fifa_overall', 'sb_actions']
    pd.DataFrame([dict(field=k, group='wspolne', table=k.split('_')[0], type='category' if k == 'tm_liga' else 'numeric')
                  for k in fields]).to_csv(raw/'slownik_cech.csv', index=False)
    for (role, split), part in df.groupby(['role', 'split']):
        path = raw / role / split
        path.mkdir(parents=True, exist_ok=True)
        part[KEY + ['h','y','tm_eur_t','tm_eur_h','tm_wpis_w_polroczu_h']].to_csv(path/'wynik.csv.gz', index=False)
        for source in PREP['VARIANTS']:
            cols = common + (['fifa_overall'] if 'fifa' in source else []) + (['sb_actions'] if 'statsbomb' in source else [])
            part[KEY + cols].to_csv(path/f'X_{source}.csv.gz', index=False)
        matches = []
        for k in (1, 2, 3):
            seq = part[KEY + ['sb_actions']].copy()
            seq['match_id'] = k
            seq['match_date'] = (pd.to_datetime(seq.t) - pd.Timedelta(days=k*7)).dt.date
            seq['sb_actions'] += k - 2
            matches.append(seq)
        pd.concat(matches).to_csv(path/'mecze_statsbomb.csv.gz', index=False)
    (BASE/'prepared').mkdir()
    PREP['enrich'](raw, raw/'features.csv', raw/'daily.npz', BASE/'prepared')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generate', action='store_true', help='Regenerate only the fictional CSV.')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.generate:
        generate()
    else:
        if not (BASE/'prepared').exists():
            prepare()
        subprocess.run([sys.executable, '03_fit.py', '--demo', '--workers', str(args.workers)], check=True)
        subprocess.run(['Rscript', '--vanilla', '04_tables_figures.R', str(BASE/'scores')], check=True)
