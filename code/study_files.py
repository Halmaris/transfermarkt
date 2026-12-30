"""Read shared inputs and rebuild redundant model splits from the archived features."""

import csv
import hashlib
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

KEY = ['tm_id', 't']


@cache
def _entries(index):
    with index.open(encoding='utf-8', newline='') as stream:
        return {row['path']: row for row in csv.DictReader(stream)}


@cache
def _scratch():
    return TemporaryDirectory(prefix='valuation-')


def _features(folder, table, role):
    """Select the published fields for one role, in dictionary order."""
    prefix = {'fifa': 'fifa', 'statsbomb': 'sb', 'mecze_statsbomb': 'mecze_sb'}[table]
    schema = pd.read_csv(folder/f'{prefix}_slownik.csv')
    fields = schema.loc[schema.group.isin(['wspolne', role]), 'field'].tolist()
    if table == 'mecze_statsbomb':
        fields = ['match_date', 'match_id'] + fields
    return pd.read_parquet(folder/f'{table}.parquet', columns=KEY + fields).set_index(KEY)


@cache
def _matrix(root, path, digest):
    """Recover the archived split without writing working files to the project."""
    folder = root/'Modele/cechy'
    role = path.parent.parent.name
    tm = pd.read_csv(path.with_name('X_tm.csv.gz'), dtype=str, keep_default_na=False)
    tm['tm_id'] = tm.tm_id.astype('int64')
    tm = tm.set_index(KEY)
    target = Path(_scratch().name)/digest/path.name
    target.parent.mkdir(exist_ok=True)
    if path.name == 'odslony_dzienne.npz':
        with np.load(root/'Cechy_dodatkowe/wikipedia_odslony_v3/panel/odslony_dzienne.npz') as data:
            days = pd.MultiIndex.from_arrays([data['tm_id'].astype('int64'), data['t'].astype(str)])
            rows = days.get_indexer(tm.index)
            if (rows < 0).any():
                raise ValueError(f'Missing readership window: {path}')
            np.savez_compressed(target, tm_id=data['tm_id'][rows].astype('int64'),
                                t=data['t'][rows].astype('U10'), views=data['views'][rows].astype('float32'))
    else:
        if path.name == 'mecze_statsbomb.csv.gz':
            matches = _features(folder, 'mecze_statsbomb', role)
            df = matches.loc[matches.index.isin(tm.index)].sort_values(['t', 'tm_id', 'match_date', 'match_id'])
        else:
            # Only use provider fields for the requested variant, before the enrichment columns.
            tables = [t for t in ('fifa', 'statsbomb') if t in path.name]
            extra = [_features(folder, t, role).loc[tm.index] for t in tables]
            pos = tm.columns.get_loc('contract_year_gap') if 'contract_year_gap' in tm else len(tm.columns)
            df = pd.concat([tm.iloc[:, :pos], *extra, tm.iloc[:, pos:]], axis=1)
        df.to_csv(target, compression={'method': 'gzip', 'compresslevel': 2, 'mtime': 0})
    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Archived split differs: {path}')
    return target


def input_file(path):
    """Prefer new files and resolve only the inputs listed in the archive."""
    path = Path(path)
    if path.is_file():
        return path
    logical = path.resolve()
    for root in logical.parents:
        index = root/'shared-inputs.csv'
        if index.is_file():
            alias = _entries(index).get(logical.relative_to(root).as_posix())
            if alias:
                logical = root/alias['shared_path']
                if logical.is_file():
                    return logical
            matrices = root/'matrix-inputs.csv'
            if matrices.is_file():
                row = _entries(matrices).get(logical.relative_to(root).as_posix())
                if row:
                    return _matrix(root, logical, row['sha256'])
            break
    return path
