"""Construct Transfermarkt predictors using records available at the forecast origin."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from datetime import date, timedelta
from math import log
from pathlib import Path
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[1] / 'private/data'
# Exclude illness, rest and nonspecific fitness reports from injury counts.
TRAUMA = re.compile(r'injur|fractur|broken|tear|torn|ruptur|sprain|strain|bruis|contusion|dislocat|'
                    r'concussion|knock|lacerat|cut wound|muscular problems|'
                    r'(?:ankle|knee|hamstring|adductor|calf|thigh|achilles tendon|groin|hip) problems', re.I)
META = {}
CATEGORIES = {'kraj_urodzenia', 'pozycja', 'klub', 'liga', 'kraj_ligi'}


def describe(name, description, group='wspolne'):
    META['tm_' + name] = {'group': group, 'opis': description,
                          'type': 'category' if name in CATEGORIES else 'numeric'}


describe('wiek', 'Wiek w latach z daty urodzenia TM.')
describe('kraj_urodzenia', 'Kraj urodzenia z profilu TM, uzgodniony przy obecności w obu kopiach.')
describe('klub', 'Identyfikator ostatniego klubu z datowanego transferu lub występu klubowego, maks. 365 dni; kategoria.')
describe('liga', 'Kod ostatniej ligi krajowej potwierdzonej rozegranym meczem tego klubu w poprzednich 365 dniach.')
describe('kraj_ligi', 'Kraj ostatniej potwierdzonej ligi krajowej klubu.')
describe('pozycja', 'Pozycja w ostatnim wyjściowym składzie klubowym TM w poprzednich 365 dniach.')
describe('wycena_eur', 'Ostatnia dostępna dodatnia kwota TM do t, zgodna z panelem.')
describe('dni_od_wyceny', 'Wiek ostatniej dostępnej dodatniej kwoty TM w dniach.')
describe('ostatni_wpis_bez_kwoty', 'Czy ostatni surowy wpis wyceny do t ma kod 0 (kreska na wykresie).')
describe('wyceny_365', 'Liczba różnych dni z dodatnią, niesprzeczną wyceną w ostatnich 365 dniach.')
describe('maks_wycena_eur', 'Najwyższa dotąd dodatnia, niesprzeczna kwota TM.')
for months in (6, 12):
    describe(f'zmiana_log_{months}m', f'Logarytm ilorazu kwoty w t i na koniec półrocza sprzed {months} miesięcy.')
describe('urazy_365', 'Liczba różnych dni z udokumentowanym początkiem urazu w ostatnich 365 dniach; brak wpisu = NA.')
describe('dni_od_urazu', 'Dni od ostatniego udokumentowanego początku urazu; brak historii = NA.')
describe('dni_urazow_zakonczonych_365', 'Liczba różnych dni w oknie 365 dni z urazami zakończonymi najpóźniej w t; brak potwierdzonych odcinków = NA.')
describe('uraz_bez_powrotu_30', 'Czy dla któregoś z urazów rozpoczętych w ostatnich 30 dniach do t nie zarejestrowano powrotu; brak początków = NA.')
describe('mecze_klub_180', 'Liczba udokumentowanych dodatniominutowych występów klubowych w 180 dniach; brak obserwacji = NA.')
describe('minuty_klub_180', 'Suma minut w tych występach. Archiwum TM częściowo pokrywa ligi i puchary.')
describe('gole_klub_180', 'Gole w udokumentowanych występach klubowych w 180 dniach.', 'pole')
describe('asysty_klub_180', 'Asysty w udokumentowanych występach klubowych w 180 dniach.', 'pole')
describe('pelne_mecze_ligowe_gk_180', 'Krajowe ligowe mecze z pozycją Goalkeeper w wyjściowym składzie, 90 minutami TM i znanym wynikiem w 180 dniach.', 'bramka')
describe('czyste_konta_gk_180', 'Liczba czystych kont zespołu w tak zdefiniowanych meczach bramkarza.', 'bramka')
describe('gole_stracone_gk_180', 'Suma bramek straconych przez zespół w tak zdefiniowanych meczach bramkarza.', 'bramka')
describe('mecze_kadra_turnieje_365', 'Potwierdzone występy w obserwowanych finałach turniejów seniorskiej kadry A w 365 dniach; brak dowodu = NA.')
describe('dni_od_meczu_kadry_turniej', 'Dni od ostatniego potwierdzonego występu w obserwowanych finałach turniejów kadry A.')
describe('mecze_sezon_ligowy', 'Udokumentowane występy w ostatniej zweryfikowanej zamkniętej edycji ligi według podstawowego kodu TM; sumujemy kluby i ligi tego samego rocznika. Oddzielnie kodowane fazy i baraże nie wchodzą do sum.')
describe('gole_sezon_ligowy', 'Gole w tych występach w ostatnim zamkniętym sezonie ligowym.', 'pole')
describe('asysty_sezon_ligowy', 'Asysty według TM w tych występach w ostatnim zamkniętym sezonie ligowym.', 'pole')
describe('czyste_konta_sezon_ligowy', 'Czyste konta w ostatnim zamkniętym sezonie, wyłącznie z wierszy z potwierdzoną statystyką bramkarską TM.', 'bramka')
describe('stracone_sezon_ligowy', 'Bramki stracone w ostatnim zamkniętym sezonie, wyłącznie z wierszy z potwierdzoną statystyką bramkarską TM.', 'bramka')

# Use confirmed final matchdays in Poland and the end of Czech playoffs from 2021/22.
# Match dates: StatsBomb/indeks/kluby_mecze_do_2026-06-30.csv (38, 76, 1337).
# Sources for competition format and completion:
# https://arka.gdynia.pl/news/sezon-za-nami-legia-mistrzem-beniaminek-w-pucharach
# https://www.transfermarkt.com/pko-ekstraklasa/startseite/wettbewerb/PL1/saison_id/2019/spieltag/28
# https://www.transfermarkt.at/pko-ekstraklasa/startseite/wettbewerb/PL1/saison_id/2022
# https://ekstraklasa.org/aktualnosci/podsumowanie-34-kolejki-2023-2024/
# https://www.chanceliga.cz/novinky?id_category=0&id_team=0&start=2265
# https://www.lfafotbal.cz/ligy
# https://www.chanceliga.cz/historie/2025
LEAGUE_ENDS = {
    'PL1': {'17/18': '2018-05-20', '18/19': '2019-05-19', '19/20': '2020-07-19',
            '20/21': '2021-05-16', '21/22': '2022-05-21', '22/23': '2023-05-27',
            '23/24': '2024-05-25', '24/25': '2025-05-24', '25/26': '2026-05-23'},
    'TS1': {'20/21': '2021-05-29', '21/22': '2022-05-22', '22/23': '2023-06-04',
            '23/24': '2024-06-02', '24/25': '2025-06-01', '25/26': '2026-05-31'},
}
SALIMT_SNAPSHOT = '2025-09-11'


# Double round-robin competitions without a championship group since 2016.
TEAM_COUNTS = {'ES1': 20, 'GB1': 20, 'IT1': 20, 'L1': 18, 'NL1': 18, 'PO1': 18,
               'FR1': 20, 'RU1': 16, 'NO1': 16, 'SE1': 16, 'BRA1': 20}
CALENDAR_YEAR = {'NO1', 'SE1', 'BRA1'}


def league_closures(raw, root):
    """Use a verified season end or the next edition as an upper bound."""
    games = read(raw / 'dcaribou/games.csv.gz', 'competition_id season date home_club_id away_club_id home_club_goals away_club_goals')
    games = games[games.competition_id.isin(TEAM_COUNTS) & games.home_club_goals.str.fullmatch(r'\d+') & games.away_club_goals.str.fullmatch(r'\d+')].copy()
    games['year'] = games.season.astype(int)
    calendar = games.competition_id.isin(CALENDAR_YEAR)
    games.loc[calendar, 'year'] = games.loc[calendar, 'date'].str[:4].astype(int)
    results = {code: dict(ends) for code, ends in LEAGUE_ENDS.items()}
    timelines = defaultdict(dict)
    for (code, year), g in games[games.year >= 2016].groupby(['competition_id', 'year']):
        pairs = set(zip(g.home_club_id, g.away_club_id))
        clubs = set(g.home_club_id) | set(g.away_club_id)
        n = 18 if code == 'FR1' and year >= 2023 else TEAM_COUNTS[code]
        complete = len(clubs) == n and len(g) == len(pairs) == n * (n - 1) and all(a != b for a, b in pairs)
        timelines[code][year] = (g.date.min(), g.date.max() if complete else None)
    # Use earlier Norwegian and Swedish fixtures only to establish the season calendar.
    cal = read(root / 'StatsBomb/indeks/kluby_mecze_do_2026-06-30.csv', 'competition_id season_name match_id match_date team_id')
    for (comp, year), g in cal[cal.competition_id.isin(['75', '88'])].groupby(['competition_id', 'season_name']):
        if not year.isdigit() or int(year) < 2016:
            continue
        code = 'SE1' if comp == '75' else 'NO1'
        pairs = g.drop_duplicates(['match_id', 'team_id']).groupby('match_id').team_id.agg(lambda x: tuple(sorted(x)))
        frequency = pairs.value_counts()
        n = TEAM_COUNTS[code]
        complete = g.team_id.nunique() == n and all(len(pair) == 2 for pair in frequency.index) and len(frequency) == n * (n - 1) // 2 and frequency.eq(2).all()
        old = timelines[code].get(int(year))
        day1 = min(g.match_date.min(), old[0]) if old else g.match_date.min()
        day_last = g.match_date.max() if complete else None
        if old and old[1]:
            day_last = max(day_last or '', old[1])
        timelines[code][int(year)] = (day1, day_last)
    for code, seasons in timelines.items():
        results[code] = {}
        for year, (start, last) in seasons.items():
            # An incomplete fixture list cannot establish season completion.
            bound = last or seasons.get(year + 1, (None, None))[0]
            if bound:
                name = str(year) if code in CALENDAR_YEAR else f'{year % 100:02}/{(year + 1) % 100:02}'
                results[code][name] = bound
    return results


def completed_season_features(raw, players, dates, root):
    closures = league_closures(raw, root)
    columns = 'player_id team_id season_name competition_id nb_on_pitch goals assists clean_sheets goals_conceded'
    df = read(raw / 'salimt/player_performances.csv', columns, players)
    df = df[df.competition_id.isin(closures)].drop_duplicates().copy()
    key = ['player_id', 'competition_id', 'season_name', 'team_id']
    df['conflict'] = df.duplicated(key, keep=False) | df.team_id.isin(['', '0', '-'])
    metrics = ['nb_on_pitch', 'goals', 'assists', 'clean_sheets', 'goals_conceded']
    for col in metrics:
        v = pd.to_numeric(df[col], errors='coerce')
        df[col] = v.where(v.ge(0) & v.mod(1).eq(0))
    df['conflict'] |= df.nb_on_pitch.isna()
    out = {}
    for t in sorted(dates):
        scopes = []
        for code, ends in closures.items():
            eligible = [(day, season) for season, day in ends.items() if day <= t]
            if eligible:
                end, season = max(eligible)
                # Exclude ongoing seasons and histories without a subsequent edition within 15 months.
                if end <= SALIMT_SNAPSHOT and age_days(t, end) <= 458:
                    scopes.append((code, season, end))
        if not scopes:
            continue
        selected = df.merge(pd.DataFrame(scopes, columns=['competition_id', 'season_name', 'end']),
                            on=['competition_id', 'season_name'], validate='many_to_one')
        if selected.empty:
            continue
        # Aggregate confirmed records from the same edition across league changes.
        latest = selected.loc[selected.groupby('player_id').end.idxmax(), ['player_id', 'season_name']]
        selected = selected.merge(latest, on=['player_id', 'season_name'], validate='many_to_one')
        conflicts = set(selected.loc[selected.conflict, 'player_id'])
        valid = selected[(selected.nb_on_pitch > 0) & ~selected.player_id.isin(conflicts)].copy()
        valid['gk'] = ((valid.clean_sheets > 0) | (valid.goals_conceded > 0)) & (valid.clean_sheets <= valid.nb_on_pitch)
        grouped = valid.groupby('player_id')
        totals = grouped[metrics].sum().where(grouped[metrics].count().eq(grouped.size(), axis=0))
        totals.loc[~grouped.gk.all(), ['clean_sheets', 'goals_conceded']] = float('nan')
        names = ['mecze', 'gole', 'asysty', 'czyste_konta', 'stracone']
        for row in totals.itertuples():
            out[row.Index, t] = {name + '_sezon_ligowy': int(v) for name, v in zip(names, row[1:]) if pd.notna(v)}
    # In this export, outfield minutes_played can denote minutes per goal.
    return out


def read(path, cols, players=None):
    """Read only the required records and columns."""
    chunks = pd.read_csv(path, usecols=cols.split(), dtype=str, keep_default_na=False, chunksize=150000)
    return pd.concat((c if players is None else c[c.player_id.isin(players)] for c in chunks), ignore_index=True)


def history(df, key, dates):
    return {k: list(g.sort_values(dates).itertuples(index=False)) for k, g in df.groupby(key, sort=False)}


def asof(items, dates, t):
    i = bisect_right(dates, t)
    return items[i - 1] if i else None


def previous_half(t):
    return t[:4] + '-06-30' if t.endswith('-12-31') else str(int(t[:4]) - 1) + '-12-31'


def age_days(t, day):
    return (date.fromisoformat(t) - date.fromisoformat(day)).days


def profile(raw, players):
    attrs = defaultdict(lambda: [set(), set()])
    for path in ('salimt/player_profiles.csv', 'dcaribou/players.csv.gz'):
        for r in read(raw / path, 'player_id date_of_birth country_of_birth', players).itertuples():
            for i, s in enumerate((r.date_of_birth[:10], r.country_of_birth)):
                if s and s != '-':
                    attrs[r.player_id][i].add(s)
    return {pid: tuple(next(iter(s)) if len(s) == 1 else None for s in values) for pid, values in attrs.items()}


def price_features(hist, t, baseline, day):
    """Apply the panel rules for zero and conflicting quotations."""
    known = [r for r in hist if r.date <= t]
    usable = [r for r in known if r.market_value_in_eur != '0' or r.conflicting_value_same_day == '1']
    if not usable or usable[-1].conflicting_value_same_day == '1' or usable[-1].date != day or int(usable[-1].market_value_in_eur) != baseline:
        raise ValueError(f'Rozbieżna wycena początkowa dla {known[-1].player_id if known else "brak historii"} w {t}')
    valid = [r for r in usable if r.conflicting_value_same_day != '1' and int(r.market_value_in_eur) > 0]
    out = dict(wycena_eur=baseline, dni_od_wyceny=age_days(t, day),
               ostatni_wpis_bez_kwoty=int(known[-1].market_value_in_eur == '0'),
               wyceny_365=sum(age_days(t, r.date) < 365 for r in valid),
               maks_wycena_eur=max(int(r.market_value_in_eur) for r in valid))
    anchor = t
    for months in (6, 12):
        anchor = previous_half(anchor)
        r = next((r for r in reversed(usable) if r.date <= anchor), None)
        if r and r.conflicting_value_same_day != '1' and int(r.market_value_in_eur) > 0:
            out[f'zmiana_log_{months}m'] = log(baseline / int(r.market_value_in_eur))
    return out


def injuries(hist, t, start365, start30):
    # Ignore recovery information first recorded after the forecast origin.
    known = [r for r in hist if r.from_date <= t]
    if not known:
        return {}
    starts = {r.from_date for r in known if r.from_date >= start365}
    out = {'dni_od_urazu': age_days(t, known[-1].from_date)}
    if starts:
        out['urazy_365'] = len(starts)
    recent = [r for r in known if r.from_date >= start30]
    if recent:
        out['uraz_bez_powrotu_30'] = int(any(not r.end_date or r.end_date > t for r in recent))
    periods = sorted((max(start365, r.from_date), r.end_date) for r in known
                     if r.from_date <= r.end_date <= t and r.end_date >= start365)
    merged = []
    for start, end in periods:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    if merged:
        out['dni_urazow_zakonczonych_365'] = sum(age_days(end, start) + 1 for start, end in merged)
    return out


def club_histories(raw, players, apps):
    """Update dated club membership using transfers and subsequent appearances."""
    moves = []
    for sub, a, b in [('salimt/transfer_history.csv', 'from_team_id', 'to_team_id'),
                      ('dcaribou/transfers.csv.gz', 'from_club_id', 'to_club_id')]:
        df = read(raw / sub, f'player_id transfer_date {a} {b}', players)
        moves.append(df.rename(columns={'transfer_date': 'date', a: 'src', b: 'dst'}))
    moves = pd.concat(moves).drop_duplicates().query("date != '' and dst != ''")
    records, match_clubs, day_moves = defaultdict(dict), defaultdict(set), defaultdict(set)
    for r in apps.itertuples():
        if r.player_club_id:
            match_clubs[r.player_id, r.date].add(r.player_club_id)
    for (pid, day), clubs in match_clubs.items():
        records[pid][day] = next(iter(clubs)) if len(clubs) == 1 else None
    for r in moves.itertuples():
        day_moves[r.player_id, r.date].add((r.src, r.dst))
    for (pid, day), pairs in day_moves.items():
        # A loan return and a subsequent transfer can share a date.
        dests = {dst for _, dst in pairs}
        finals = dests if len(dests) == 1 else dests - {src for src, _ in pairs}
        records[pid][day] = next(iter(finals)) if len(finals) == 1 else None
    return {p: (sorted(v), v) for p, v in records.items()}


def club_data(root, players):
    raw = root / 'Transfermarkt/raw/dcaribou'
    competitions = read(raw / 'competitions.csv.gz', 'competition_id type country_name')
    comps = {r.competition_id: r for r in competitions.itertuples()}
    games = read(raw / 'games.csv.gz', 'game_id competition_id date home_club_id away_club_id home_club_goals away_club_goals')
    games = games[games.competition_id.isin(competitions.loc[competitions.type != 'national_team_competition', 'competition_id'])]
    leagues = defaultdict(dict)
    for g in games.itertuples():
        if comps[g.competition_id].type == 'domestic_league' and g.home_club_goals.isdigit() and g.away_club_goals.isdigit():
            for cid in (g.home_club_id, g.away_club_id):
                previous = leagues[cid].setdefault(g.date, g.competition_id)
                if previous != g.competition_id:
                    leagues[cid][g.date] = None
    apps = read(raw / 'appearances.csv.gz', 'player_id game_id player_club_id date goals assists minutes_played', players)
    apps = apps[apps.minutes_played.apply(lambda s: s.isdigit() and int(s) > 0)].merge(games.drop(columns='date'), on='game_id', validate='many_to_one')
    if apps.duplicated(['player_id', 'game_id']).any():
        raise ValueError('Powtórzony zawodnik–mecz w występach klubowych TM')
    lineups = read(root / 'Reprezentacje/raw/transfermarkt/game_lineups.csv.gz', 'player_id game_id date club_id type position', players)
    starters = lineups[(lineups.type == 'starting_lineup') & lineups.game_id.isin(games.game_id) & ~lineups.position.isin(['', '-', 'Missing'])]
    keepers = set(starters.loc[starters.position == 'Goalkeeper', ['player_id', 'game_id']].itertuples(index=False, name=None))
    return (apps, history(apps, 'player_id', 'date'), history(starters, 'player_id', 'date'),
            {cid: (sorted(v), v) for cid, v in leagues.items()}, comps, keepers)


def performance(apps, pid, keepers, comps):
    if not apps:
        return {}
    out = dict(mecze_klub_180=len(apps), minuty_klub_180=sum(int(r.minutes_played) for r in apps))
    for attr, name in [('goals', 'gole'), ('assists', 'asysty')]:
        vals = [getattr(r, attr) for r in apps]
        if all(s.isdigit() for s in vals):
            out[f'{name}_klub_180'] = sum(map(int, vals))
    conceded = []
    for r in apps:
        if (pid, r.game_id) in keepers and r.minutes_played == '90' and comps[r.competition_id].type == 'domestic_league':
            score = r.away_club_goals if r.player_club_id == r.home_club_id else r.home_club_goals if r.player_club_id == r.away_club_id else ''
            if score.isdigit():
                conceded.append(int(score))
    if conceded:
        out.update(pelne_mecze_ligowe_gk_180=len(conceded), czyste_konta_gk_180=conceded.count(0),
                   gole_stracone_gk_180=sum(conceded))
    return out


def build(root, proba):
    panel = read(proba / 'panel_polroczny.csv.gz', 'tm_id t status tm_eur_t tm_data_t')
    panel = panel[panel.status == 'włączony']
    if panel.empty or panel.duplicated(['tm_id', 't']).any():
        raise ValueError('Pusty panel lub powielony klucz tm_id, t.')
    players = set(panel.tm_id)
    tm = root / 'Transfermarkt'
    data = tm / 'do_2026-06-30'
    bio = profile(tm / 'raw', players)
    price = history(read(data / 'wyceny.csv.gz', 'player_id date market_value_in_eur conflicting_value_same_day', players), 'player_id', 'date')
    inj = read(data / 'absencje.csv.gz', 'player_id from_date end_date reason', players)
    inj = inj[inj.reason.str.contains(TRAUMA) & (inj.from_date != '')]
    injury_history = history(inj, 'player_id', 'from_date')
    national = read(root / 'Reprezentacje/transfermarkt/udokumentowane_wystepy_A.csv.gz', 'player_id game_id date', players)
    national = history(national.drop_duplicates(['player_id', 'game_id']), 'player_id', 'date')
    apps, games, positions, leagues, comps, keepers = club_data(root, players)
    clubs = club_histories(tm / 'raw', players, apps)
    seasons = completed_season_features(tm / 'raw', players, set(panel.t), root)
    output = []
    for r in panel.itertuples():
        pid, t = r.tm_id, r.t
        today = date.fromisoformat(t)
        start30, start180, start365 = [(today - timedelta(days=n-1)).isoformat() for n in (30, 180, 365)]
        dob, country = bio.get(pid, (None, None))
        fields = dict(wiek=age_days(t, dob) / 365.2425 if dob and dob <= t else None, kraj_urodzenia=country)
        fields.update(price_features(price.get(pid, []), t, int(r.tm_eur_t), r.tm_data_t))
        fields.update(injuries(injury_history.get(pid, []), t, start365, start30))
        starts = [v for v in positions.get(pid, []) if start365 <= v.date <= t]
        if starts:
            roles = {v.position for v in starts if v.date == starts[-1].date}
            if len(roles) == 1:
                fields['pozycja'] = next(iter(roles))
        days, events = clubs.get(pid, ([], {}))
        day = asof(days, days, t)
        if day and day >= start365 and events[day] and events[day] != '75':
            cid = events[day]
            fields['klub'] = 'TM-' + cid
            dates, runs = leagues.get(cid, ([], {}))
            league_day = asof(dates, dates, t)
            if league_day and league_day >= start365 and runs[league_day]:
                league = runs[league_day]
                fields.update(liga=league, kraj_ligi=comps[league].country_name or None)
        fields.update(performance([m for m in games.get(pid, []) if start180 <= m.date <= t], pid, keepers, comps))
        fields.update(seasons.get((pid, t), {}))
        caps = [v for v in national.get(pid, []) if v.date <= t]
        if caps:
            fields['dni_od_meczu_kadry_turniej'] = age_days(t, caps[-1].date)
            count = sum(v.date >= start365 for v in caps)
            if count:
                fields['mecze_kadra_turnieje_365'] = count
        output.append(dict(tm_id=pid, t=t, **{'tm_' + k: v for k, v in fields.items()}))
    df = pd.DataFrame(output).reindex(columns=['tm_id', 't', *META])
    for name in CATEGORIES:
        df['tm_' + name] = df['tm_' + name].astype('string')
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--proba', type=Path)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    out = args.out or args.root / 'Modele/cechy'
    df = build(args.root, args.proba or args.root / 'Proba/po_pobraniu')
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / 'tm.parquet.part', index=False)
    dictionary = pd.DataFrame.from_dict(META, orient='index').rename_axis('field').reset_index()
    dictionary.to_csv(out / 'tm_slownik.csv.part', index=False)
    (out / 'tm.parquet.part').replace(out / 'tm.parquet')
    (out / 'tm_slownik.csv.part').replace(out / 'tm_slownik.csv')
    print(f'Transfermarkt: {len(df)} obserwacji, {len(META)} cech, {out}')


if __name__ == '__main__':
    main()
