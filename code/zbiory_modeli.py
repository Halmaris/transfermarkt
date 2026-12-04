"""Write chronological feature, outcome and match-sequence splits by role."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from panel_polroczny import BASE


KEY = ['tm_id', 't']
SOURCES = {'tm': 'tm', 'fifa': 'fifa', 'statsbomb': 'sb'}
VARIANTS = {'tm': ('tm',), 'tm_fifa': ('tm', 'fifa'), 'tm_statsbomb': ('tm', 'statsbomb'),
            'tm_fifa_statsbomb': ('tm', 'fifa', 'statsbomb')}
ROLES = {'pole': 'z pola', 'bramka': 'bramkarze'}
SPLITS = {'uczacy': 'uczący', 'walidacyjny': 'walidacyjny', 'testowy': 'testowy'}
TARGETS = ['h', 'y', 'tm_eur_t', 'tm_eur_h', 'tm_wpis_w_polroczu_h']


def keys(df):
    df['tm_id'] = pd.to_numeric(df['tm_id'], errors='raise').astype('int64')
    df['t'] = pd.to_datetime(df['t'], errors='raise').dt.strftime('%Y-%m-%d')
    if df[KEY].isna().any().any():
        raise ValueError('Brak identyfikatora piłkarza lub daty prognozy.')
    return df


def dictionary(file, table):
    entries = pd.read_csv(file)
    if entries['field'].duplicated().any() or not set(entries['group']).issubset({'wspolne', *ROLES}):
        raise ValueError(f'Niespójny słownik {file.name}')
    entries['table'] = table
    return entries


def write_csv(df, directory, name):
    df.to_csv(directory/name, index=False, compression={'method': 'gzip', 'compresslevel': 2, 'mtime': 0})


def data_tables(panel, features):
    target = keys(pd.read_csv(panel))
    target = target.loc[target['status'].eq('włączony')].sort_values(['t', 'tm_id'])
    target = target.set_index(KEY, verify_integrity=True)
    catalog, tables = [], {}
    for table, prefix in SOURCES.items():
        schema = dictionary(features/f'{prefix}_slownik.csv', table)
        fields = list(schema['field'])
        df = keys(pd.read_parquet(features/f'{table}.parquet')).set_index(KEY, verify_integrity=True)
        if set(df.columns) != set(fields) or any(not col.startswith(f'{prefix}_') for col in fields):
            raise ValueError(f'Pola tabeli {table} i słownik muszą obejmować te same predyktory.')
        if len(df) != len(target) or len(target.index.difference(df.index)):
            raise ValueError(f'Tabela {table} nie odpowiada włączonym parom zawodnik–półrocze.')
        if 'type' not in schema.columns:
            schema['type'] = ['numeric' if pd.api.types.is_numeric_dtype(df[c]) else 'category' for c in fields]
        catalog.append(schema)
        tables[table] = df.loc[target.index, fields]
    schema = pd.concat(catalog, ignore_index=True)
    if schema['field'].duplicated().any():
        raise ValueError('Ta sama nazwa cechy pojawia się w kilku źródłach.')
    return target, pd.concat(tables.values(), axis=1), schema


def sequences(features, target):
    data = keys(pd.read_parquet(features/'mecze_statsbomb.parquet'))
    schema = dictionary(features/'mecze_sb_slownik.csv', 'sekwencja_statsbomb')
    data['match_date'] = pd.to_datetime(data['match_date'], errors='raise').dt.strftime('%Y-%m-%d')
    if data.duplicated(KEY+['match_id']).any() or data['match_date'].isna().any() or (data['match_date'] > data['t']).any():
        raise ValueError('Duplikat meczu, brak daty lub mecz rozegrany po dacie prognozy.')
    data = data.sort_values(['t', 'tm_id', 'match_date', 'match_id']).set_index(KEY)
    match_counts = data.groupby(level=KEY, sort=False).size().reindex(target.index, fill_value=0)
    if set(data.index.unique()) != set(target.index) or not np.array_equal(match_counts, target['mecze_sb']):
        raise ValueError('Liczba meczów w sekwencji różni się od liczby występów w panelu.')
    if not set(schema['field']).issubset(data.columns):
        raise ValueError('Nie znaleziono wszystkich cech sekwencji wymienionych w słowniku.')
    return data, schema


def prepare(panel, features, out):
    target, x, schema = data_tables(panel, features)
    series, series_schema = sequences(features, target)
    counts, missing = [], []
    for role, label in ROLES.items():
        applicable = schema[schema['group'].isin(['wspolne', role])]
        sequence_cols = series_schema.loc[series_schema['group'].isin(['wspolne', role]), 'field'].tolist()
        for split_name, split_label in SPLITS.items():
            subset = target[target['grupa'].eq(label) & target['zbior'].eq(split_label)]
            directory = out/role/split_name
            directory.mkdir(parents=True)
            write_csv(subset[TARGETS].reset_index(), directory, 'wynik.csv.gz')
            group_x = x.loc[subset.index, applicable['field']]
            numeric = group_x[applicable.loc[applicable['type'].eq('numeric'), 'field']]
            if np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
                raise ValueError(f'Nieskończony predyktor w grupie {role} ({split_name}).')
            for name, n_missing in group_x.isna().sum().items():
                missing.append((role, split_name, name, len(subset), n_missing, group_x[name].nunique()))
            for variant, sources in VARIANTS.items():
                fields = applicable.loc[applicable['table'].isin(sources), 'field'].tolist()
                write_csv(group_x[fields].reset_index(), directory, f'X_{variant}.csv.gz')
                counts.append((role, split_name, variant, len(subset), subset.index.get_level_values('tm_id').nunique(), len(fields)))
            seq = series.loc[series.index.isin(subset.index), ['match_date', 'match_id', *sequence_cols]]
            write_csv(seq.reset_index(), directory, 'mecze_statsbomb.csv.gz')
    pd.DataFrame(counts, columns=['grupa', 'zbior', 'wariant', 'obserwacje', 'zawodnicy', 'cechy']).to_csv(out/'liczebnosci.csv', index=False)
    pd.DataFrame(missing, columns=['grupa', 'zbior', 'cecha', 'obserwacje', 'braki', 'rozne_wartosci']).to_csv(out/'braki_cech.csv', index=False)
    pd.concat([schema, series_schema], ignore_index=True).to_csv(out/'slownik_cech.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=Path, default=BASE/'Proba/po_pobraniu/panel_polroczny.csv.gz')
    parser.add_argument('--cechy', type=Path, default=BASE/'Modele/cechy')
    parser.add_argument('--out', type=Path, default=BASE/'Modele/zbiory')
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Publish the matrices after validating all role and date splits.
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Katalog wynikowy zawiera już dane. Do nowego przebiegu wskaż osobny --out.')
    with tempfile.TemporaryDirectory(dir=args.out.parent) as work:
        staging = Path(work)/'zbiory'
        prepare(args.panel, args.cechy, staging)
        staging.replace(args.out)
