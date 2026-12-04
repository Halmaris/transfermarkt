"""Link dated EA ratings to the Transfermarkt player index."""

import argparse
import csv
import gzip
import io
import re
import zipfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pandas as pd

from wybierz_fifa import CUTOFF, FILES, ROOT, norm, read_rows


NAME_FIELDS = ('long_name', 'full_name', 'name', 'Name', 'commonName', 'short_name')
ID_FIELDS = ('player_id', 'profile_id', 'ID', 'id', 'url', 'URL', 'image')
DOB_FIELDS = ('dob', 'birthdate', 'birth_date')
DATE_FIELDS = ('fifa_update_date', 'update_as_of', 'date', 'version_date', 'version')
POSITION_FIELDS = ('player_positions', 'positions', 'Position', 'position')
RATING_FIELDS = ('overall', 'overall_rating', 'OVR', 'overallRating', 'Overall')
POSITIONS = set('GK RB RWB CB LB LWB CDM CM CAM RM LM RW LW CF ST'.split())


@lru_cache(maxsize=100000)
def birth_date(value):
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}.*', value):
        return value[:10]
    american = re.match(r'^(\d{1,2})/(\d{1,2})/(\d{4})\b', value)
    if american:
        return f'{american[3]}-{int(american[1]):02}-{int(american[2]):02}'
    return ''


def read_tm(root):
    """Match in the full index before restricting the cohort."""
    directory = root / 'Transfermarkt'
    aliases, birthdays = defaultdict(set), defaultdict(set)
    sources = [
        ('raw/salimt/player_profiles.csv', ('player_name', 'name_in_home_country', 'player_slug')),
        ('raw/dcaribou/players.csv.gz', ('name',)),
    ]
    for path, names in sources:
        for row in read_rows(directory / path):
            tm = int(row['player_id'])
            date = birth_date(row['date_of_birth'])
            if date:
                birthdays[tm].add(date)
            for field in names:
                name = norm(re.sub(r'\s*\(\d+\)\s*$', '', row[field]))
                if name and len(name) > 1:
                    aliases[tm].add(name)
    keys = defaultdict(set)
    for tm, names in aliases.items():
        if len(birthdays[tm]) == 1:
            date, = birthdays[tm]
            for name in names:
                keys[date, name].add(tm)
    roster = {int(r['player_id']) for r in read_rows(directory / 'indeks/identyfikatory_pilkarzy.csv.gz')}
    return keys, roster


def scan_fifa(root):
    """Keep dated rating updates across league changes."""
    birthdays, aliases, by_date = defaultdict(set), defaultdict(set), defaultdict(list)
    seen_bio = set()
    for source, template, fixed_date, _ in FILES:
        # The April file covers women and the June change list lacks EA identifiers.
        if source in ('fc26_april', 'fc26_wc_june'):
            continue
        delimiter = '|' if source == 'fifa23_march' else ','
        member = template.format(gender='male')
        with zipfile.ZipFile(root / 'FIFA/raw' / (source + '.zip')) as archive:
            with archive.open(member) as stream:
                header = next(csv.reader(io.TextIOWrapper(stream, encoding='utf-8-sig'), delimiter=delimiter))
            def first(fields):
                return next((field for field in fields if field in header), None)
            id_col, dob_col, date_col = first(ID_FIELDS), first(DOB_FIELDS), first(DATE_FIELDS)
            pos_col, ovr_col = first(POSITION_FIELDS), first(RATING_FIELDS)
            names = [field for field in NAME_FIELDS if field in header]
            extra = [field for field in ('firstName', 'lastName', 'player_url', 'fifa_version') if field in header]
            fields = {id_col, dob_col, date_col, pos_col, ovr_col, *names, *extra} - {None}
            n = 0
            with archive.open(member) as stream:
                for df in pd.read_csv(stream, sep=delimiter, usecols=list(fields), dtype=str,
                                      chunksize=180000, keep_default_na=False):
                    if source == 'fc24':
                        df = df[df.fifa_version.isin(('24', '24.0'))].copy()
                        if df.empty:
                            continue
                    if id_col in ('url', 'URL'):
                        df['fifa_id'] = df[id_col].str.rstrip('/').str.rsplit('/', n=1).str[-1]
                    elif id_col == 'image':
                        digits = df[id_col].str.extract(r'/players/(\d{3})/(\d{3})/')
                        df['fifa_id'] = digits[0] + digits[1]
                    else:
                        df['fifa_id'] = df[id_col]
                    df = df[df.fifa_id.str.fullmatch('[0-9]+', na=False)].copy()
                    df['fifa_id'] = df.fifa_id.astype('int32')
                    df['dob_std'] = df[dob_col] if dob_col else ''
                    if 'firstName' in df:
                        df['ea_name'] = df.firstName + ' ' + df.lastName
                    bio_cols = ['fifa_id', 'dob_std', *names] + (['ea_name'] if 'ea_name' in df else [])
                    unique = df.drop_duplicates(bio_cols)
                    has_slug = 'player_url' in df
                    for row in unique[bio_cols + (['player_url'] if has_slug else [])].itertuples(index=False, name=None):
                        bio = row[:-1] if has_slug else row
                        if bio in seen_bio:
                            continue
                        seen_bio.add(bio)
                        fid, dob, *variants = bio
                        date = birth_date(dob)
                        if date:
                            birthdays[fid].add(date)
                        if has_slug:
                            parts = row[-1].split('/player/')[-1].split('/')
                            if len(parts) >= 2 and parts[0] == str(fid):
                                variants.append(parts[1])
                        aliases[fid].update(s for s in map(norm, variants) if len(s) > 1)
                    df['fifa_date'] = fixed_date or df[date_col]
                    role = {p: p.split(',')[0].strip() for p in df[pos_col].unique()}
                    rating = {s: int(m[1]) if (m := re.fullmatch(r'(\d{1,2})(?:[+-]\d+)?', s)) else 0
                              for s in df[ovr_col].unique()}
                    df['position'] = df[pos_col].map(role)
                    df['ovr'] = df[ovr_col].map(rating)
                    df = df[df.position.isin(POSITIONS) & df.ovr.between(1, 99) & (df.fifa_date <= CUTOFF)]
                    for date, group in df.groupby('fifa_date', sort=False):
                        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', date):
                            raise ValueError(f'Brak daty ISO w {source}: {date!r}')
                        by_date[date].append(group[['fifa_id', 'position', 'ovr']].astype({'position':'category', 'ovr':'uint8'}))
                    n += len(df)
            print(source, n, flush=True)
    return aliases, birthdays, by_date


def link_players(aliases, birthdays, tm_keys, roster):
    """Require a unique two-way name and birth-date match."""
    candidates = defaultdict(set)
    inverse = defaultdict(set)
    for fid, names in aliases.items():
        if len(birthdays[fid]) != 1:
            continue
        birth, = birthdays[fid]
        for name in names:
            candidates[fid].update(tm_keys.get((birth, name), ()))
        for tm in candidates[fid]:
            inverse[tm].add(fid)
    links = {}
    for fid, ids in candidates.items():
        if len(ids) == 1:
            tm, = ids
            if tm in roster and len(inverse[tm]) == 1:
                links[fid] = tm
    return links


def main(root, output):
    tm_keys, roster = read_tm(root)
    aliases, birthdays, by_date = scan_fifa(root)
    links = link_players(aliases, birthdays, tm_keys, roster)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.partial')
    totals, conflicting, used = 0, 0, set()
    with gzip.open(temporary, 'wt', compresslevel=2, newline='') as dest:
        header = ['tm_id', 'fifa_id', 'fifa_date', 'position', 'match_method']
        csv.writer(dest).writerow(header)
        for date, pieces in sorted(by_date.items()):
            df = pd.concat(pieces, ignore_index=True)
            df = df[df.fifa_id.isin(links)].drop_duplicates()
            conflict = df.fifa_id.duplicated(keep=False)
            conflicting += df.loc[conflict, 'fifa_id'].nunique()
            df = df[~conflict].copy()
            df['tm_id'] = df.fifa_id.map(links)
            df['fifa_date'] = date
            df['match_method'] = 'alias_dob_1to1'
            df[header].to_csv(dest, index=False, header=False)
            totals += len(df)
            used.update(df.fifa_id)
    temporary.replace(output)
    print(f'Osoby TM w zakresie: {len(roster)}. FIFA z ID: {len(aliases)}. '
          f'Powiązania z oceną: {len(used)}. Daty: {len(by_date)}. '
          f'Wykluczone sprzeczne gracz-daty: {conflicting}. Wiersze: {totals}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    main(args.root, args.output or args.root / 'Proba/fifa_tm.csv.gz')
