"""Construct half-year player panels and the four enriched modelling datasets."""

import argparse
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / 'code'))
from study_files import input_file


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
    from ea_ratings import link_ratings, write_rating_features
    from event_features import write_event_features
    from match_records import match_calendar, scan, link, END
    from panel import (porownaj_kopie, prepare, sprawdz_zapis, podsumowanie, verify_archive,
                       verify_coverage, write_counts, write_panel)
    from tm_features import write_tm_features
    from tm_scope import select_tm_records

    index = data/'StatsBomb/indeks'
    calendar = index/'kluby_mecze_do_2026-06-30.csv'
    tm, cohort, models = data/'Transfermarkt', data/'Proba/po_pobraniu', data/'Modele'
    if (models/'zbiory').is_dir() and any((models/'zbiory').iterdir()):
        raise FileExistsError(f'The base splits already exist in {models}. Use --stage enrich to reuse them.')
    cohort.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    verify_archive(data/'StatsBomb')
    select_tm_records(tm, index/'ligi_sezony.csv', calendar)
    ratings = data/'Proba/fifa_tm.csv.gz'
    link_ratings(data, ratings)

    # Verify match coverage before constructing the common player–date population.
    dates, expected = match_calendar(data, END)
    sources = scan(data, None, cohort, 3, dates, expected)
    link(data, cohort, dates, expected, sources)
    verify_coverage(cohort, calendar)
    panel = cohort/'panel_polroczny.csv.gz'
    write_panel(cohort/'statsbomb_tm.csv.gz', tm/'do_2026-06-30/wyceny.csv.gz', ratings, panel)
    counts = cohort/'liczebnosci_zbiorow.csv'
    write_counts(panel, counts)
    n = pd.read_csv(counts).query('zbior == "łącznie" and grupa == "łącznie"').obserwacje_zawodnik_polrocze.item()
    if n == 0:
        raise ValueError('The linked player panel is empty.')

    features = models/'cechy'
    porownaj_kopie(panel).to_csv(models/'bledy_modelu_bazowego.csv', index=False)
    write_tm_features(data, cohort, features)
    write_rating_features(data, cohort, features)
    write_event_features(data, cohort, features)
    with TemporaryDirectory(dir=models) as tmp:
        prepared = Path(tmp)/'zbiory'
        prepare(panel, features, prepared)
        prepared.rename(models/'zbiory')
    sizes = pd.read_csv(models/'zbiory/liczebnosci.csv')
    assert len(sizes) == 24 and sizes.groupby('wariant').obserwacje.sum().eq(n).all()
    sprawdz_zapis(models, n)
    podsumowanie(models, cohort)


def enrich(base, panel, daily_file, out):
    # Read textual category codes literally, including 0 and NA.
    opts = dict(dtype=str, keep_default_na=False)
    extra = pd.read_csv(panel, usecols=KEY + FIELDS, **opts).set_index(KEY, verify_integrity=True)[FIELDS]
    with np.load(daily_file, allow_pickle=False) as data:
        days = pd.MultiIndex.from_arrays([data[k].astype(str) for k in KEY], names=KEY)
        raw = data['views']
        views = raw.astype('float32')
    assert days.is_unique and views.shape == (len(days), 112) and np.array_equal(raw, views, equal_nan=True)
    schema = pd.read_csv(input_file(base/'slownik_cech.csv'))
    added = pd.DataFrame({'field': FIELDS, 'group': 'wspolne', 'table': 'tm',
                          'type': ['category' if c == 'national_team_level' else 'numeric' for c in FIELDS]})
    pd.concat([schema.loc[schema.field.ne(OLD_CAPS)], added]).to_csv(out/'slownik_cech.csv', index=False)
    population = set()
    for role in ('pole', 'bramka'):
        for split in ('uczacy', 'walidacyjny', 'testowy'):
            source, target = base/role/split, out/role/split
            target.mkdir(parents=True)
            keys = pd.read_csv(input_file(source/'wynik.csv.gz'), usecols=KEY, **opts)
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
            # A reconstructed sequence only exists for this Python process.
            for name in ('wynik.csv.gz', 'mecze_statsbomb.csv.gz'):
                original = input_file(source/name)
                if name == 'mecze_statsbomb.csv.gz' and not (source/name).is_file():
                    shutil.copyfile(original, target/name)
                else:
                    (target/name).symlink_to(os.path.relpath(original, target))
            for variant in VARIANTS:
                name = f'X_{variant}.csv.gz'
                x = pd.read_csv(input_file(source/name), **opts).set_index(KEY, verify_integrity=True)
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
            from injuries import publish
            publish(data, data/'Eksperyment_100')
        if out.exists():
            parser.error(f'Choose a new output directory: {out}')
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            enrich(base, panel, daily, Path(tmp))
            Path(tmp).rename(out)
        print(f'Prepared the four input sets for both roles in {out}')
