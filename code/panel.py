"""Build half-year observations, score persistence and verify the chronological model splits."""

import csv
import gzip
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date
from math import log
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from study_files import input_file

# Construct half-year player observations on common source coverage.


BASE = Path(__file__).resolve().parents[1] / 'private/data'
LAST_ORIGIN = '2025-12-31'


def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def half_end(day):
    return day[:4] + ('-06-30' if day[5:7] <= '06' else '-12-31')


def next_half(end):
    if end.endswith('-06-30'):
        return end[:4] + '-12-31'
    return str(int(end[:4]) + 1) + '-06-30'


def split(end):
    if end < '2024-01-01':
        return 'uczący'
    if end < '2025-01-01':
        return 'walidacyjny'
    return 'testowy'


def appearances(path):
    # Count a player–match appearance once across eligible competitions.
    matches = defaultdict(set)
    for r in rows(path):
        end = half_end(r['sb_date'])
        if end <= LAST_ORIGIN:
            matches[r['tm_id'], end].add(r['match_id'])
    return matches


def price_history(path, players):
    # Preserve zero source quotations for audit.
    prices = defaultdict(dict)
    for r in rows(path):
        pid = r['player_id']
        if pid in players:
            value = None if r['conflicting_value_same_day'] == '1' else int(r['market_value_in_eur'])
            prices[pid][r['date']] = value
    raw = {p: (sorted(v), v) for p, v in prices.items()}
    # Use the latest available amount and leave same-day conflicts unresolved.
    usable = {p: ([d for d in days if v[d] != 0], v) for p, (days, v) in raw.items()}
    return usable, raw


def rating_history(path, players):
    # Retain the latest eligible snapshot within each half-year.
    ratings = defaultdict(dict)
    for r in rows(path):
        pid, day = r['tm_id'], r['fifa_date']
        if pid not in players or day > LAST_ORIGIN:
            continue
        end = half_end(day)
        val = day, r['fifa_id'], r['position']
        current = ratings[pid].get(end)
        if current is None or day > current[0]:
            ratings[pid][end] = val
        elif current[0] == day and current != val:
            raise ValueError(f'Sprzeczne oceny FIFA dla {pid} w dniu {day}')
    return {p: (sorted(v), v) for p, v in ratings.items()}


def asof(history, pid, day):
    days, values = history.get(pid, ([], {}))
    i = bisect_right(days, day) - 1
    return (days[i], values[days[i]]) if i >= 0 else ('', None)


def price_state(day, value):
    if not day:
        return 'brak_wyceny'
    if value is None:
        return 'konflikt_kwot'
    if value <= 0:
        return 'kwota_niedodatnia'
    return ''


def panel(matches, prices, raw_prices, ratings, max_age):
    for pid, end in sorted(matches, key=lambda k: (k[1], int(k[0]))):
        horizon = next_half(end)
        start_day, start_value = asof(prices, pid, end)
        target_day, target_value = asof(prices, pid, horizon)
        raw_start_day, raw_start = asof(raw_prices, pid, end)
        raw_target_day, raw_target = asof(raw_prices, pid, horizon)
        _, rating = asof(ratings, pid, end)
        fifa_day, fifa_id, role = rating or ('', '', '')
        fifa_age = (date.fromisoformat(end) - date.fromisoformat(fifa_day)).days if fifa_day else None
        reason = price_state(start_day, start_value)
        status = f'start_{reason}' if reason else ''
        if not status:
            reason = price_state(target_day, target_value)
            status = f'cel_{reason}' if reason else ''
        if not status and not rating:
            status = 'brak_oceny_FIFA'
        if not status and max_age is not None and fifa_age > max_age:
            status = 'stara_ocena_FIFA'
        if not status and not role:
            status = 'brak_pozycji_FIFA'
        group = ('bramkarze' if role == 'GK' else 'z pola') if role else ''
        y = log(target_value / start_value) if not status else None
        delta_eur = target_value - start_value if start_value is not None and target_value is not None else None
        yield dict(tm_id=pid, t=end, h=horizon, zbior=split(end), status=status or 'włączony',
                   grupa=group, mecze_sb=len(matches[pid, end]), fifa_id=fifa_id,
                   fifa_data=fifa_day, fifa_wiek_dni=fifa_age, fifa_pozycja=role,
                   tm_data_t=start_day, tm_eur_t=start_value, tm_data_h=target_day,
                   tm_eur_h=target_value, tm_wpis_w_polroczu_t=int(half_end(start_day) == end) if start_day else None,
                   tm_wpis_w_polroczu_h=int(target_day > end) if target_day else None,
                   tm_ostatni_wpis_t=raw_start_day, tm_kwota_surowa_t=raw_start,
                   tm_ostatni_wpis_h=raw_target_day, tm_kwota_surowa_h=raw_target,
                   zmiana_eur=delta_eur, y=y)


def write_panel(appearances_file, prices_file, ratings_file, out, max_age=365):
    matches = appearances(appearances_file)
    players = {pid for pid, end in matches}
    prices, raw_prices = price_history(prices_file, players)
    data = list(panel(matches, prices, raw_prices, rating_history(ratings_file, players), max_age))
    if not data:
        raise ValueError('Brak występów do daty granicznej')
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix('.part')
    with gzip.open(partial, 'wt', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    partial.replace(out)
    print('Kwalifikacja:', Counter(r['status'] for r in data))
    print('Próba:', Counter((r['zbior'], r['grupa']) for r in data if r['status'] == 'włączony'))


# Write chronological feature, outcome and match-sequence splits by role.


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


# Score forecasts on the original euro scale and compare them with persistence.


def bledy(v_t, v_h, y_hat):
    """Weight each player date equally and divide percentage error by endpoint value."""
    v_t, v_h, y_hat = [np.asarray(x, dtype='float64') for x in (v_t, v_h, y_hat)]
    if v_t.ndim != 1 or not len(v_t) or not (v_t.shape == v_h.shape == y_hat.shape):
        raise ValueError('Oczekiwano niepustych wektorów równej długości.')
    if np.any(v_t <= 0) or np.any(v_h <= 0) or not all(np.isfinite(x).all() for x in (v_t, v_h, y_hat)):
        raise ValueError('Metryki panelu wymagają dodatnich kwot i skończonych prognoz.')
    with np.errstate(over='raise', invalid='raise'):
        blad_eur = v_t * np.exp(y_hat) - v_h
        blad_pp = 100 * blad_eur / v_t
        blad_log = y_hat - np.log(v_h / v_t)
        return {
            'mae_eur': float(np.abs(blad_eur).mean()),
            'mape_proc': float(100 * (np.abs(blad_eur) / v_h).mean()),
            'rmse_eur': float(np.sqrt(np.square(blad_eur).mean())),
            'mae_zmiany_pp': float(np.abs(blad_pp).mean()),
            'rmse_zmiany_pp': float(np.sqrt(np.square(blad_pp).mean())),
            'mae_log': float(np.abs(blad_log).mean()),
            'rmse_log': float(np.sqrt(np.square(blad_log).mean())),
        }


def porownaj_kopie(panel):
    """Carry the current value forward for every test observation."""
    df = pd.read_csv(panel, usecols=['tm_id', 't', 'zbior', 'grupa', 'status', 'tm_eur_t',
                                    'tm_eur_h', 'tm_wpis_w_polroczu_h'])
    df = df.loc[df['status'].eq('włączony')]
    if df.duplicated(['tm_id', 't']).any():
        raise ValueError('Powtórzone pary zawodnik–data.')
    result = []
    for (split, role), part in df.groupby(['zbior', 'grupa'], sort=False):
        cohorts = {'wszystkie': part, 'nowa_wycena_TM': part[part['tm_wpis_w_polroczu_h'].eq(1)]}
        for label, cohort in cohorts.items():
            summary = dict(zbior=split, grupa=role, proba=label, n=len(cohort),
                           n_zawodnikow=cohort['tm_id'].nunique())
            if len(cohort):
                summary.update(bledy(cohort['tm_eur_t'], cohort['tm_eur_h'], np.zeros(len(cohort))))
            result.append(summary)
    return pd.DataFrame(result)


# Build the common player panel and count observations by split.


def verify_archive(directory):
    archive = directory / 'zdarzenia.zip'
    # The downloader verifies the archive CRC before publication.
    with (directory / 'indeks/ligi_sezony.csv').open() as stream:
        expected = {r['event_file'] for r in csv.DictReader(stream) if int(r['available_matches']) > 0}
    with ZipFile(archive) as z:
        files = z.namelist()
    if set(files) != expected or len(files) != len(expected):
        raise ValueError('Lista sezonów w ZIP różni się od katalogu z pobrania.')


def verify_coverage(out, calendar):
    # Verify event coverage for each competition–season before linking players.
    expected = defaultdict(set)
    with calendar.open() as stream:
        for row in csv.DictReader(stream):
            expected[row['competition_id'], row['season_id']].add(row['match_id'])
    with (out / 'statsbomb_pokrycie_wystepow.csv').open() as stream:
        found = {(r['competition_id'], r['season_id']): int(r['found_matches']) for r in csv.DictReader(stream)}
    if found != {k: len(v) for k, v in expected.items()}:
        raise ValueError('W co najmniej jednym ligosezonie liczba odzyskanych ID różni się od indeksu meczów.')
    return len(set.union(*expected.values()))


def write_counts(panel, out):
    counts, players, keys = Counter(), defaultdict(set), set()
    for r in rows(panel):
        pid, day = r['tm_id'], r['t']
        if (pid, day) in keys:
            raise ValueError(f'Powtórzona obserwacja {pid}, {day}')
        keys.add((pid, day))
        if r['status'] != 'włączony':
            continue
        if r['zbior'] != split(day) or r['h'] != next_half(day) or r['h'] > '2026-06-30':
            raise ValueError(f'Niezgodna data lub przydział do zbioru dla {pid}, {day}')
        if r['tm_data_t'] > day or r['fifa_data'] > day or r['tm_data_h'] > r['h']:
            raise ValueError(f'Niezgodna data źródłowa dla {pid}, {day}')
        for group in (r['grupa'], 'łącznie'):
            for subset in (r['zbior'], 'łącznie'):
                counts[subset, group] += 1
                players[subset, group].add(pid)
    with out.with_suffix('.tmp').open('w', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['zbior', 'grupa', 'obserwacje_zawodnik_polrocze', 'unikalni_zawodnicy'])
        for subset in ('uczący', 'walidacyjny', 'testowy', 'łącznie'):
            for group in ('z pola', 'bramkarze', 'łącznie'):
                w.writerow([subset, group, counts[subset, group], len(players[subset, group])])
    out.with_suffix('.tmp').replace(out)
    print(out.read_text(), flush=True)


# Build the four input matrices and score persistence on the common cohort.


def sprawdz_zapis(out, total):
    data = out/'zbiory'
    dictionary = pd.read_csv(input_file(data/'slownik_cech.csv'))
    metrics = pd.read_csv(out/'bledy_modelu_bazowego.csv').query("proba == 'wszystkie'")
    unique = set()
    for role, name in ROLES.items():
        allowed = dictionary[dictionary['group'].isin(['wspolne', role])]
        for part, part_name in SPLITS.items():
            directory = data/role/part
            y = pd.read_csv(input_file(directory/'wynik.csv.gz')).set_index(KEY, verify_integrity=True)
            if unique.intersection(y.index):
                raise ValueError('Klucz występuje w kilku zbiorach lub w obu grupach pozycji.')
            unique.update(y.index)
            log_ratio = np.log(y['tm_eur_h']/y['tm_eur_t'])
            if not np.allclose(log_ratio, y['y'], rtol=1e-12, atol=1e-12):
                raise ValueError('Zapisana zmienna zależna różni się od logarytmu ilorazu wycen.')
            baseline = metrics[metrics.grupa.eq(name) & metrics.zbior.eq(part_name)].iloc[0]
            loss = (y['tm_eur_h'] - y['tm_eur_t']).abs()
            if len(y) != baseline['n'] or not np.allclose([loss.mean(), 100*(loss/y['tm_eur_h']).mean(), np.sqrt((loss**2).mean())],
                                                         baseline[['mae_eur', 'mape_proc', 'rmse_eur']].to_numpy(float)):
                raise ValueError('Błędy bazowe nie zgadzają się z zapisanymi wartościami w euro.')
            for variant, src in VARIANTS.items():
                # Check the actual headers and row keys read by the estimators.
                file = directory/f'X_{variant}.csv.gz'
                fields = list(pd.read_csv(file, nrows=0).columns)
                expected = allowed.loc[allowed['table'].isin(src), 'field'].tolist()
                ids = pd.read_csv(file, usecols=KEY).set_index(KEY, verify_integrity=True)
                if fields != KEY+expected or not ids.index.equals(y.index):
                    raise ValueError(f'Niezgodność kluczy lub wariantu źródeł w {file}')
            matches = pd.read_csv(input_file(directory/'mecze_statsbomb.csv.gz'), usecols=KEY+['match_id', 'match_date'])
            if (matches.duplicated(KEY+['match_id']).any() or (matches.match_date > matches.t).any()
                    or set(matches.set_index(KEY).index.unique()) != set(y.index)):
                raise ValueError('Niepoprawne klucze lub daty sekwencji w pliku wynikowym.')
    if len(unique) != total:
        raise ValueError('Zapisane zbiory obejmują inną liczbę kluczy niż panel.')


def podsumowanie(out, proba):
    panel = pd.read_csv(proba/'panel_polroczny.csv.gz', usecols=['tm_id', 'status', 'tm_wpis_w_polroczu_h'])
    included = panel.loc[panel.status.eq('włączony')]
    coverage = pd.read_csv(proba/'statsbomb_pokrycie_wystepow.csv')
    metrics = pd.read_csv(out/'bledy_modelu_bazowego.csv')
    main = metrics.loc[metrics.proba.eq('wszystkie')].set_index(['zbior', 'grupa'])
    def liczba(x, decimals=0):
        return f'{x:,.{decimals}f}'.replace(',', ' ').replace('.', ',')
    report = ['# Błąd prognozy bez zmiany wyceny', '',
              f'Obliczenie z dnia {date.today():%d.%m.%Y} obejmuje {liczba(coverage.found_matches.sum())} meczów '
              f'w {int(coverage.found_matches.gt(0).sum())} ligosezonach. Do wspólnej próby zakwalifikowano {liczba(len(included))} '
              f'par zawodnik–półrocze u {liczba(included.tm_id.nunique())} zawodników.', '',
              'Prognoza przypisuje zawodnikowi obecną wycenę na koniec następnego półrocza. '
              'Każda para zawodnik–półrocze ma jednakową wagę. MAPE jest liczone względem dodatniej kwoty końcowej.', '',
              '| Zbiór | Grupa | Obserwacje | MAE [EUR] | MAPE [%] | RMSE [EUR] |',
              '|---|---|---:|---:|---:|---:|']
    for split in SPLITS.values():
        for role in ROLES.values():
            r = main.loc[split, role]
            report.append(f'| {split} | {role} | {liczba(r.n)} | {liczba(r.mae_eur)} | '
                          f'{liczba(r.mape_proc, 2)} | {liczba(r.rmse_eur)} |')
    carried = int(included.tm_wpis_w_polroczu_h.eq(0).sum())
    report.extend(['', f'Dla {liczba(carried)} obserwacji końcowa kwota pochodzi z wcześniejszego półrocza '
                   'z powodu braku nowej dodatniej wyceny w archiwum. W takich wierszach błąd prognozy bazowej jest zerowy.', '',
                   'Plik `bledy_modelu_bazowego.csv` zawiera niezaokrąglone MAE i RMSE w EUR oraz osobny wynik '
                   'dla wierszy ze świeżą wyceną końcową. Plik `zbiory/liczebnosci.csv` zawiera liczebności '
                   'poszczególnych wariantów i liczbę predyktorów. Definicje miar opisano w `OPIS.md`.'])
    path = out/'WYNIKI_BAZOWE.md'
    temp = path.with_suffix('.tmp')
    temp.write_text('\n'.join(report)+'\n', encoding='utf-8')
    temp.replace(path)
