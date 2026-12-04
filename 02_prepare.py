"""Construct half-year player panels and the four enriched modelling datasets."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent / 'code'
KEY = ['tm_id', 't']
FIELDS = [
    'contract_year_gap', 'contract_days_left', 'contract_day_precision',
    'wiki_en_odslony_dzien_28', 'wiki_en_odslony_dzien_84_poprz', 'wiki_en_zmiana_log_28_84',
    'wiki_liczba_jezykow', 'wiki_zmiana_jezykow_1r', 'national_team_level',
    'wiki_dni_z_odczytem_28', 'wiki_dni_z_odczytem_84', 'tm_kadra_a_o_stawke_365', 'tm_kadra_a_sparingi_365',
]
OLD_CAPS = 'tm_mecze_kadra_turnieje_365'
VARIANTS = ('tm', 'tm_fifa', 'tm_statsbomb', 'tm_fifa_statsbomb')


def build_base(data):
    crosswalk = data/'Transfermarkt/indeks/slownik_klubow_sb_tm.csv'
    if not crosswalk.is_file():
        raise FileNotFoundError(f'Supply your dated club crosswalk as described in README.md: {crosswalk}')
    index = data/'StatsBomb/indeks'
    commands = [
        ('wybierz_transfermarkt.py', '--katalog', data/'Transfermarkt', '--katalog-sb', index/'ligi_sezony.csv',
         '--mecze-sb', index/'kluby_mecze_do_2026-06-30.csv'),
        ('indeks_dat_fifa_tm.py', '--root', data),
        ('stan_proby_po_pobraniu.py', '--root', data),
        ('przygotuj_modele.py', '--root', data),
    ]
    for script, *args in commands:
        subprocess.run([sys.executable, CODE/script, *args], check=True)


def enrich(base, panel, daily_file, out):
    # Read textual category codes literally, including 0 and NA.
    opts = dict(dtype=str, keep_default_na=False)
    extra = pd.read_csv(panel, usecols=KEY + FIELDS, **opts).set_index(KEY, verify_integrity=True)[FIELDS]
    with np.load(daily_file, allow_pickle=False) as data:
        days = pd.MultiIndex.from_arrays([data[k].astype(str) for k in KEY], names=KEY)
        raw = data['views']
        views = raw.astype('float32')
    assert days.is_unique and views.shape == (len(days), 112) and np.array_equal(raw, views, equal_nan=True)
    schema = pd.read_csv(base/'slownik_cech.csv')
    added = pd.DataFrame({'field': FIELDS, 'group': 'wspolne', 'table': 'tm',
                          'type': ['category' if c == 'national_team_level' else 'numeric' for c in FIELDS]})
    pd.concat([schema.loc[schema.field.ne(OLD_CAPS)], added]).to_csv(out/'slownik_cech.csv', index=False)
    population = set()
    for role in ('pole', 'bramka'):
        for split in ('uczacy', 'walidacyjny', 'testowy'):
            source, target = base/role/split, out/role/split
            target.mkdir(parents=True)
            keys = pd.read_csv(source/'wynik.csv.gz', usecols=KEY, **opts)
            index = pd.MultiIndex.from_frame(keys[KEY])
            if not index.is_unique or population.intersection(index):
                raise ValueError(f'Overlapping player dates in {role}/{split}')
            population.update(index)
            aligned = extra.loc[index]
            position = days.get_indexer(index)
            if (position < 0).any():
                raise ValueError('Missing dates in the readership register')
            np.savez_compressed(target/'odslony_dzienne.npz', tm_id=keys.tm_id.to_numpy('int64'),
                                t=keys.t.to_numpy('U10'), views=views[position])
            for name in ('wynik.csv.gz', 'mecze_statsbomb.csv.gz'):
                (target/name).symlink_to(os.path.relpath(source/name, target))
            for variant in VARIANTS:
                name = f'X_{variant}.csv.gz'
                x = pd.read_csv(source/name, **opts).set_index(KEY, verify_integrity=True)
                pd.testing.assert_index_equal(x.index, index)
                df = pd.concat([x.drop(columns=OLD_CAPS), aligned], axis=1, verify_integrity=True)
                df.to_csv(target/name, compression={'method': 'gzip', 'compresslevel': 2, 'mtime': 0})
    if population != set(extra.index):
        raise ValueError('The enriched panel and the model splits cover different player dates')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('private/data'))
    parser.add_argument('--out', type=Path, default=Path('private/prepared'))
    parser.add_argument('--stage', choices=['all', 'base', 'enrich'], default='all')
    args = parser.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    if args.stage in ('base', 'all'):
        build_base(data)
    if args.stage in ('enrich', 'all'):
        panel = data/'Eksperyment_tm_kadra365_100/dane/panel_cech.csv.gz'
        daily = data/'Cechy_dodatkowe/wikipedia_odslony_v3/panel/odslony_dzienne.npz'
        for path in (panel, daily):
            if not path.is_file():
                parser.error(f'Supply the dated private register described in README.md: {path}')
        base = data/'Eksperyment_100/polrocze_urazy/zbiory'
        if not base.is_dir():
            subprocess.run([sys.executable, CODE/'rozszerz_cechy_urazow.py', '--root', data,
                            '--out', data/'Eksperyment_100'], check=True)
        if out.exists():
            parser.error(f'Choose a new output directory: {out}')
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            enrich(base, panel, daily, Path(tmp))
            Path(tmp).rename(out)
        print(f'Prepared the four input sets for both roles in {out}')
