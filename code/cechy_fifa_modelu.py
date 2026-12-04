"""Extract FIFA/EA attributes from the dated snapshot selected for each player."""

import argparse
import csv
import hashlib
import io
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from indeks_dat_fifa_tm import DATE_FIELDS, ID_FIELDS, POSITION_FIELDS, RATING_FIELDS
from panel_polroczny import LAST_ORIGIN
from wybierz_fifa import FILES, ROOT

# Map each attribute to its eligible roles and source-specific column names.
DEFINITIONS = [
    ('overall', 'wspolne', 'Ocena ogólna EA', RATING_FIELDS),
    ('potential', 'wspolne', 'Ocena potencjału rozwoju EA', ('potential',)),
    ('position', 'wspolne', 'Pierwsza pozycja w migawce', POSITION_FIELDS),
    ('second_position', 'wspolne', 'Druga pozycja na liście EA, jeśli podana', ()),
    ('preferred_foot', 'wspolne', 'Preferowana noga', ('preferred_foot', 'profile_preferred_foot', 'Preferred foot')),
    ('weak_foot', 'wspolne', 'Ocena słabszej nogi, 1–5', ('weak_foot','profile_weak_foot','Weak foot','weakFootAbility')),
    ('reputation', 'wspolne', 'Reputacja międzynarodowa w grze, 1–5', ('international_reputation','profile_international_reputation')),
    ('height_cm', 'wspolne', 'Wzrost zawodnika w centymetrach', ('height_cm','Height','height')),
    ('weight_kg', 'wspolne', 'Masa zawodnika w kilogramach', ('weight_kg','Weight','weight')),
    ('reactions', 'wspolne', 'Szybkość reakcji', ('movement_reactions','reactions','Reactions')),
    ('short_passing', 'wspolne', 'Krótkie podania', ('attacking_short_passing','short_passing','Short Passing','shortPassing')),
    ('long_passing', 'wspolne', 'Długie podania', ('skill_long_passing','long_passing','Long Passing','longPassing')),
    ('composure', 'wspolne', 'Opanowanie zawodnika', ('mentality_composure','composure','Composure')),
    ('strength', 'wspolne', 'Siła fizyczna', ('power_strength','strength','Strength')),
    ('skill_moves', 'pole', 'Ocena wykonywania zwodów, 1–5', ('skill_moves','profile_skill_moves','Skill moves','skillMoves')),
    ('pace', 'pole', 'Tempo, ocena zbiorcza PAC', ('pace','PAC','pac','Pace')),
    ('shooting', 'pole', 'Strzały, ocena zbiorcza SHO', ('shooting','SHO','sho','Shooting')),
    ('passing', 'pole', 'Podania, ocena zbiorcza PAS', ('passing','PAS','pas','Passing')),
    ('dribbling', 'pole', 'Drybling, ocena zbiorcza DRI', ('DRI','dri')),
    ('defending', 'pole', 'Obrona, ocena zbiorcza DEF', ('defending','DEF','def','Defending')),
    ('physical', 'pole', 'Fizyczność, ocena zbiorcza PHY', ('physic','PHY','phy','Physicality')),
    ('acceleration', 'pole', 'Przyspieszenie', ('movement_acceleration','acceleration','Acceleration')),
    ('sprint', 'pole', 'Prędkość sprintu', ('movement_sprint_speed','sprint_speed','Sprint Speed','sprintSpeed','Sprint')),
    ('finishing', 'pole', 'Wykończenie akcji', ('attacking_finishing','finishing','Finishing')),
    ('heading', 'pole', 'Precyzja gry głową', ('attacking_heading_accuracy','heading_accuracy','Heading Accuracy','headingAccuracy','Heading')),
    ('vision', 'pole', 'Przegląd pola', ('mentality_vision','vision','Vision')),
    ('interceptions', 'pole', 'Przechwyty', ('mentality_interceptions','interceptions','Interceptions')),
    ('standing_tackle', 'pole', 'Odbiór piłki w pozycji stojącej', ('defending_standing_tackle','standing_tackle','Standing Tackle','standingTackle','Standing')),
    ('stamina', 'pole', 'Wytrzymałość', ('power_stamina','stamina','Stamina')),
    ('ball_control', 'pole', 'Kontrola piłki', ('skill_ball_control','ball_control','Ball Control','ballControl','Ball')),
    ('dribbling_skill', 'pole', 'Indywidualna umiejętność dryblingu', ('skill_dribbling','Dribbling','dribbling')),
    ('defensive_awareness', 'pole', 'Ustawianie się w defensywie', ('defending_marking_awareness','defensive_awareness','Def Awareness','defensiveAwareness','Def')),
    ('crossing', 'pole', 'Dośrodkowania', ('attacking_crossing','crossing','Crossing')),
    ('gk_diving', 'bramka', 'Interwencje bramkarza w wyskoku', ('goalkeeping_diving','gk_diving','GK Diving','gkDiving')),
    ('gk_handling', 'bramka', 'Chwyt piłki', ('goalkeeping_handling','gk_handling','GK Handling','gkHandling')),
    ('gk_kicking', 'bramka', 'Wykop piłki', ('goalkeeping_kicking','gk_kicking','GK Kicking','gkKicking')),
    ('gk_positioning', 'bramka', 'Ustawianie się bramkarza', ('goalkeeping_positioning','gk_positioning','GK Positioning','gkPositioning')),
    ('gk_reflexes', 'bramka', 'Refleks bramkarza', ('goalkeeping_reflexes','gk_reflexes','GK Reflexes','gkReflexes')),
    ('gk_speed', 'bramka', 'Szybkość bramkarza', ('goalkeeping_speed',)),
    ('days_since_rating', 'wspolne', 'Liczba dni od daty wykorzystanej oceny do dnia prognozy', ()),
]
CATEGORICAL = {'preferred_foot', 'position', 'second_position'}
RANGES = {'height_cm': (130, 230), 'weight_kg': (40, 140),
          **dict.fromkeys(('weak_foot', 'reputation', 'skill_moves'), (1, 5))}
GROUPS = {name: group for name, group, _, _ in DEFINITIONS}
FEATURES = [name for name in GROUPS if name != 'days_since_rating']
SOURCES = [spec for spec in FILES if spec[0] not in ('fc26_april', 'fc26_wc_june')]


def desired_dates(index_path):
    """Find the last dated rating in each half-year."""
    keys = ['tm_id', 'fifa_id', 'fifa_date', 'position']
    records = []
    for df in pd.read_csv(index_path, usecols=keys, chunksize=250000):
        df = df[df.fifa_date <= LAST_ORIGIN].copy()
        df['half'] = df.fifa_date.str[:4] + np.where(df.fifa_date.str[5:7] <= '06', 'A', 'B')
        records.append(df.sort_values('fifa_date').drop_duplicates(['fifa_id','half'], keep='last'))
    return (pd.concat(records).sort_values('fifa_date').drop_duplicates(['fifa_id','half'], keep='last')
            .drop(columns='half').rename(columns={'position':'expected_position'}))


def source_columns(source, header):
    first = lambda names: next((n for n in names if n in header), None)
    fields = {var: first(names) for var, _, _, names in DEFINITIONS}
    if 'skill_dribbling' in header:
        fields['dribbling'] = 'dribbling'
    if source == 'fc24_ea_oct':
        # Dribbling here is an individual skill.
        fields.update(short_passing='Shot', long_passing='Long', gk_diving='Pace', gk_handling='Shooting',
                      gk_kicking='Passing', gk_positioning='Physicality', gk_reflexes='GK', gk_speed='Defending')
    if source == 'fc25_launch':
        fields['gk_speed'] = 'DEF'   # Goalkeeper summary ratings: DIV, HAN, KIC, REF, SPD, POS.
    fields['alternative'] = first(('Alternative positions', 'alternatePositions'))
    return fields


def extract_features(raw, source, fields):
    """Decode current ratings and units within the selected snapshot."""
    out = raw[['fifa_id', 'fifa_date']].copy()
    roles = raw[fields['position']].str.split(',', n=2, expand=True)
    out['position'] = roles[0].str.strip()
    if fields['alternative']:
        out['second_position'] = raw[fields['alternative']].str.split(',').str[0].str.strip().replace('', None)
    else:
        out['second_position'] = roles[1].str.strip() if 1 in roles else None
    for name in FEATURES:
        if name in ('position', 'second_position'):
            continue
        column = fields[name]
        if not column:
            out[name] = None if name in CATEGORICAL else np.nan
            continue
        values = raw[column].str.strip()
        if name == 'preferred_foot':
            out[name] = values.str.lower().map({'left':'left', 'right':'right'})
            continue
        if name in ('height_cm', 'weight_kg') and source == 'fc25_launch':
            unit = 'cm' if name == 'height_cm' else 'kg'
            values = values.str.extract(r'^(\d+(?:\.\d+)?)\s*' + unit, expand=False)
        else:
            values = values.str.replace(r'(?<=\d)[+-]\d+$', '', regex=True)
        numeric = pd.to_numeric(values, errors='coerce')
        if name == 'weight_kg' and source in ('fifa23_march', 'fifa23_april8', 'fifa23_april20'):
            numeric = (numeric * 0.45359237).round()
        lo, hi = RANGES.get(name, (1, 99))
        out[name] = numeric.where(numeric.between(lo, hi)).astype('float32')
    for group, other_role in [('pole', out.position == 'GK'), ('bramka', out.position != 'GK')]:
        out.loc[other_role, [n for n in FEATURES if GROUPS[n] == group]] = np.nan
    for field in ('fifa_version', 'fifa_update'):
        out[field] = pd.to_numeric(raw[field], errors='raise') if field in raw else 0
    return out


def repair_club_columns(stream):
    """Realign the two short exports for unattached players."""
    reader = csv.reader(io.TextIOWrapper(stream, encoding='utf-8-sig'))
    header = next(reader)
    start, end = header.index('club_id'), header.index('club_joined')
    text = io.StringIO(newline='')
    writer = csv.writer(text)
    writer.writerow(header)
    for row in reader:
        if len(row) != len(header):
            country = row[end:end+8]
            known_country = (len(country) == 8 and country[0].isdigit() and
                             country[3] == 'Friendly International' and country[4].startswith('https://cdn.sofifa.net'))
            if len(row) != len(header)-2 or any(row[start:end]) or (any(country) and not known_country):
                raise ValueError('Nierozpoznany układ kartoteki klubowej w pliku FIFA.')
            row[end:end] = ['', '']
        writer.writerow(row)
    return pa.BufferReader(text.getvalue().encode())


def collect(source, template, fixed_date, root, pairs, codes):
    """Stream the archive and retain the requested player dates."""
    if fixed_date and fixed_date not in codes:
        return []
    sep = '|' if source == 'fifa23_march' else ','
    tables = []
    member = template.format(gender='male')
    with zipfile.ZipFile(root / 'FIFA/raw' / (source + '.zip')) as z:
        with z.open(member) as h:
            header = next(csv.reader(io.TextIOWrapper(h, encoding='utf-8-sig'), delimiter=sep))
        f_id = next(k for k in ID_FIELDS if k in header)
        f_date = next((k for k in DATE_FIELDS if k in header), None)
        stats = None
        if source == 'fifa23_march':
            with z.open('players_stats.csv') as h:
                stats = pd.read_csv(h, sep=sep, dtype=str, keep_default_na=False).drop_duplicates()
        fields = source_columns(source, header + ([] if stats is None else list(stats.columns)))
        wanted = {f_id, f_date, 'fifa_version', 'fifa_update', *fields.values()}.intersection(header)
        with z.open(member) as h:
            inp = repair_club_columns(h) if source in ('fc24_march', 'fc25_june') else h
            stream = pacsv.open_csv(inp, read_options=pacsv.ReadOptions(block_size=16 * 1024**2),
                                    parse_options=pacsv.ParseOptions(delimiter=sep),
                                    convert_options=pacsv.ConvertOptions(include_columns=sorted(wanted),
                                                                         column_types=dict.fromkeys(wanted, pa.string())))
            for batch in stream:
                ids = batch.column(f_id).to_pandas()
                if f_id in ('URL','url'):
                    ids = ids.str.rstrip('/').str.rsplit('/', n=1).str[-1]
                if f_id == 'image':
                    parts = ids.str.extract(r'/players/(\d{3})/(\d{3})/')
                    ids = parts[0] + parts[1]
                ids = pd.to_numeric(ids, errors='coerce').fillna(-1).astype('int64')
                dates = (pd.Series(fixed_date, index=ids.index) if fixed_date
                         else batch.column(f_date).to_pandas())
                keys = ids * len(codes) + dates.map(codes).fillna(-1).astype('int64')
                keep = dates.isin(codes) & keys.isin(pairs)
                if source == 'fc24':
                    keep &= batch.column('fifa_version').to_pandas().isin(['24','24.0'])
                if not keep.any():
                    continue
                df = batch.filter(pa.array(keep)).to_pandas()
                df['fifa_id'] = ids[keep].to_numpy()
                df['fifa_date'] = dates[keep].to_numpy()
                if stats is not None:
                    df = df.merge(stats, on='id', how='left')
                tables.append(extract_features(df, source, fields))
    return tables


def cache_table(root):
    """Key the extract by code, linked identities, horizon and source snapshots."""
    directory = root / 'FIFA/cache_modelu'
    directory.mkdir(exist_ok=True)
    cache = directory / 'cechy_polroczne.parquet'
    index = root / 'Proba/fifa_tm.csv.gz'
    inputs = [index, *(root / 'FIFA/raw' / (src + '.zip') for src, *_ in SOURCES)]
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(str((LAST_ORIGIN, SOURCES)).encode())
    for p in inputs:
        digest.update(str((p.name,p.stat().st_size,p.stat().st_mtime_ns)).encode())
    version = digest.hexdigest().encode()
    if cache.exists() and pq.read_schema(cache).metadata.get(b'inputs') == version:
        print('Wykorzystano pamięć podręczną', cache, flush=True)
        return pd.read_parquet(cache)
    eligible = desired_dates(index)
    codes = {s:i for i,s in enumerate(sorted(eligible.fifa_date.unique()))}
    pairs = pd.Index(eligible.fifa_id * len(codes) + eligible.fifa_date.map(codes))
    tables = []
    for source, template, day, _ in SOURCES:
        tables.extend(collect(source, template, day, root, pairs, codes))
        print('Odczytano', source, flush=True)
    raw = pd.concat(tables, ignore_index=True).drop_duplicates()
    key = ['fifa_id','fifa_date']
    # For same-day releases, prefer the later edition or update.
    order = raw.fifa_version * 100000 + raw.fifa_update
    latest = order.groupby([raw.fifa_id, raw.fifa_date]).transform('max')
    raw = raw.loc[order.eq(latest), key + FEATURES].drop_duplicates()
    dup = raw.duplicated(key, keep=False)
    if dup.any():
        grouped = raw[dup].groupby(key, sort=False)
        resolved = grouped.first().mask(grouped.nunique() > 1)
        raw = pd.concat([raw[~dup],resolved.reset_index()], ignore_index=True)
    cache_df = eligible.merge(raw, on=key, how='left', validate='one_to_one')
    if cache_df.overall.isna().any() or not cache_df.position.eq(cache_df.expected_position).all():
        raise ValueError('Brak lub sprzeczność rzeczywistej migawki z indeksem dat FIFA.')
    cache_df = cache_df.drop(columns='expected_position')
    table = pa.Table.from_pandas(cache_df, preserve_index=False)
    table = table.replace_schema_metadata({**table.schema.metadata, b'inputs':version})
    tmp = cache.with_suffix(f'.{os.getpid()}.tmp')
    pq.write_table(table, tmp, compression='zstd')
    tmp.replace(cache)
    print('Wiersze w pamięci podręcznej:', len(cache_df), flush=True)
    return cache_df


def main(root, proba, out):
    start = time.monotonic()
    panel = pd.read_csv(proba / 'panel_polroczny.csv.gz', usecols=[
        'tm_id','t','status','grupa','fifa_id','fifa_data','fifa_wiek_dni','fifa_pozycja'])
    panel = panel[panel.status.eq('włączony')].copy()
    if panel.empty or panel.duplicated(['tm_id','t']).any():
        raise ValueError('Pusty panel lub niejednoznaczne klucze tm_id, t.')
    if panel.fifa_id.isna().any() or (panel.fifa_data > panel.t).any():
        raise ValueError('Brak identyfikatora FIFA lub data migawki po dniu prognozy.')
    panel['fifa_id'] = panel.fifa_id.astype('int64')
    data = panel.merge(cache_table(root), left_on=['tm_id','fifa_id','fifa_data'],
                       right_on=['tm_id','fifa_id','fifa_date'], how='left', validate='many_to_one')
    data['days_since_rating'] = (pd.to_datetime(data.t) - pd.to_datetime(data.fifa_data)).dt.days
    if (data.overall.isna().any() or not data.position.eq(data.fifa_pozycja).all()
            or not data.days_since_rating.eq(data.fifa_wiek_dni).all()
            or not data.grupa.eq('bramkarze').eq(data.position.eq('GK')).all()):
        raise ValueError('Nieodtworzona migawka, wiek oceny lub pozycja w panelu.')
    labels = pd.DataFrame([('fifa_' + field, group, 'category' if field in CATEGORICAL else 'numeric', desc)
                           for field, group, desc, _ in DEFINITIONS], columns=['field','group','type','opis'])
    features = data[['tm_id','t',*GROUPS]].rename(columns={v:'fifa_' + v for v in GROUPS})
    out.mkdir(exist_ok=True, parents=True)
    missing = []
    for (t, group), df in data.groupby(['t','grupa']):
        for field, scope in GROUPS.items():
            if scope in ('wspolne', 'bramka' if group == 'bramkarze' else 'pole'):
                missing.append((t,group,'fifa_' + field,len(df),int(df[field].isna().sum())))
    for name, frame in [('fifa_slownik.csv', labels),
                        ('fifa_braki.csv', pd.DataFrame(missing, columns=['t','grupa','field','n','n_brak'])),
                        ('fifa.parquet', features)]:
        tmp = out / (name + f'.{os.getpid()}.tmp')
        if name.endswith('.csv'):
            frame.to_csv(tmp, index=False)
        else:
            frame.to_parquet(tmp, index=False, compression='zstd')
        tmp.replace(out / name)
    print(f'{len(features)} wierszy, {len(labels)} cech, {time.monotonic()-start:.1f} s.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--proba', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    main(args.root, args.proba or args.root / 'Proba/po_pobraniu', args.out or args.root / 'Modele/cechy')
