"""Select dated Transfermarkt observations in the StatsBomb competition scope."""
import argparse
import csv
import gzip
import re
import sqlite3
import tempfile
from datetime import date, timedelta
from collections import Counter, defaultdict
from pathlib import Path

# Map competition phases separately from relegation playoffs.
TM_CODES = {
    6: 'NL1', 7: 'FR1', 8: 'FR2', 9: 'L1', 10: 'L2', 11: 'ES1',
    13: 'PO1', 35: 'EL', 38: 'PL1', 42: 'ES2', 44: 'MLS1 POUS',
    46: 'BE1 EJPL POBE BPO4', 51: 'SC1 SCPM SCPA', 55: 'EURO',
    60: 'GR1 POGR S1PO GRPL', 75: 'SE1', 76: 'TS1 T1MR T1AR T1EL',
    77: 'DK1 DKAR DKMR', 78: 'KR1', 80: 'C1', 84: 'IT2 POSB',
    85: 'TR1', 88: 'NO1', 108: 'JAP1', 111: 'URU1 URUC URUI URUP',
    119: 'L1PO', 121: 'L2PO', 124: 'SLO1 SLAR SLMR', 125: 'BASU',
    226: 'RESE', 231: 'RTIP', 249: 'SE2', 260: 'DK2 DK2P DK2R',
    274: 'EJPD', 280: 'FRR2', 283: 'PON2', 286: 'SWRP', 292: 'FRR1',
    295: 'PTRL', 353: 'UCOL', 357: 'PO2', 1035: 'BE2 BE2A BE2E',
    1256: 'RESU', 1290: 'QSLR', 1337: 'FLAP', 1339: 'POLL',
    1522: 'UNG1', 1848: 'PL2', 1892: 'ELQ', 1893: 'PLSC',
    1899: 'CLQ', 1972: 'POPU', 1985: 'J1YV',
}
LIMIT = '2026-06-30'
BASE = Path(__file__).resolve().parents[1] / 'private/data'

def records(file):
    """Read records from the dated source archive."""
    opener = gzip.open if file.suffix == '.gz' else open
    with opener(file, 'rt', encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def export(file, header, rows):
    file.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if file.suffix == '.gz' else open
    tmp = file.with_name(file.name + '.part')
    with opener(tmp, 'wt', encoding='utf-8', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(header)
        w.writerows(rows)
    tmp.replace(file)


def short_season(season):
    if '/' in season:
        a, b = season.split('/')
        return a[-2:] + '/' + b[-2:]
    return season


def catalog(file, matches):
    """Map StatsBomb competitions and seasons to the Transfermarkt scope."""
    result, teams = {}, defaultdict(dict)
    for row in records(file):
        key = (int(row['competition_id']), int(row['season_id']))
        result[key] = dict(row, first_match='', last_match='')
    for row in records(matches):
        key = (int(row['competition_id']), int(row['season_id']))
        day = row['match_date']
        if not day or day > LIMIT:
            continue
        r = result[key]
        r['first_match'] = min(r['first_match'] or day, day)
        r['last_match'] = max(r['last_match'], day)
        teams[key][row['team_id']] = row['team_name']
    return result, teams


def match_clubs(root, sb_teams, clubs, names, squads):
    """Resolve eligible club identities within their competition context."""
    index = root / 'indeks'
    lookup = {r['sb_team_id']: r for r in records(index / 'slownik_klubow_sb_tm.csv')}
    extra = index / 'uzupelnienia_uczestnikow.csv'
    if extra.exists():
        for r in records(extra):
            key = int(r['sb_competition_id']), int(r['sb_season_id'])
            clubs[key, r['club_id']].add('terminarz')
    actual, rows = {}, []
    for key, teams in sorted(sb_teams.items()):
        for sid, name in sorted(teams.items()):
            found = lookup.get(sid, {})
            cid = found.get('tm_club_id', '')
            label = found.get('tm_club_name', '')
            method = found.get('match_method', 'brak_powiazania_w_slowniku')
            if cid:
                names[cid] = label
                actual[key, cid] = clubs.get((key, cid), set()) | {'mecz_StatsBomb'}
            rows.append([*key, sid, name, cid, label, method])
    export(index/'mapowanie_klubow_statsbomb.csv',
           ['sb_competition_id','sb_season_id','sb_team_id','sb_team_name','tm_club_id',
            'tm_club_name','match_method'],rows)
    squads = {(c,s,club,p) for c,s,club,p in squads if ((c,s),club) in actual}
    euro = index / 'pilkarze_euro2020_uefa_tm.csv'
    if euro.exists():
        for r in records(euro):
            if ((55,43),r['tm_team_id']) in actual and r['tm_player_id']:
                squads.add((55,43,r['tm_team_id'],r['tm_player_id']))
    return actual, names, squads


def competition_members(catalogue, raw):
    """Identify club membership in the eligible competitions."""
    clubs, names, squads = defaultdict(set), {}, set()
    by_code, by_code_season = defaultdict(list), defaultdict(list)
    for key, r in catalogue.items():
        if not r['first_match'] or r['first_match'] > LIMIT:
            continue
        for code in TM_CODES.get(key[0], '').split():
            by_code[code].append(key)
            season = short_season(r['season_name'])
            if key[0] == 1893 and r['season_name'] == '2025':
                season = '25/26'
            if key[0] == 1985:
                season = '25/26'
            by_code_season[code, season].append(key)

    for r in records(raw / 'salimt' / 'team_details.csv'):
        names[r['club_id']] = re.sub(r' \(\d+\)$', '', r['club_name'])
    for r in records(raw / 'dcaribou' / 'clubs.csv.gz'):
        names[r['club_id']] = r['name']

    # The Japanese 2026 transition tournament uses code J1YV.
    # Participants: https://www.transfermarkt.com/j1-100-year-vision-league/teilnehmer/pokalwettbewerb/J1YV
    jclubs = '6632 2241 9598 2697 3958 23568 596 6631 593 828 1062 3828 23581 21975 1066 1022 672 9597 22171 3734'.split()
    names['21975'] = 'Mito HollyHock'
    for key in by_code['J1YV']:
        for cid in jclubs:
            clubs[key, cid].add('uczestnicy_J1YV')

    for r in records(raw / 'salimt' / 'team_competitions_seasons.csv'):
        cid = r['club_id']
        names.setdefault(cid, r['team_name'])
        for key in by_code_season.get((r['competition_id'], r['season_season']), []):
            if key[0] != 1972 or cid == '238':
                clubs[key, cid].add('tabela_klubu')

    for r in records(raw / 'salimt' / 'player_performances.csv'):
        cid = r['team_id']
        for key in by_code_season.get((r['competition_id'], r['season_name']), []):
            if key[0] == 1972 and cid != '238':
                continue
            if not any(float(r[x] or '0') > 0 for x in ('nb_in_group', 'nb_on_pitch')):
                continue
            clubs[key, cid].add('kadra_lub_wystep')
            names.setdefault(cid, r['team_name'])
            squads.add((*key, cid, r['player_id']))

    # Align calendar-year leagues by match dates.
    games = {}
    for r in records(raw / 'dcaribou' / 'games.csv.gz'):
        for key in by_code.get(r['competition_id'], []):
            window = catalogue[key]
            if not window['first_match'] <= r['date'] <= min(window['last_match'], LIMIT):
                continue
            pair = [r['home_club_id'], r['away_club_id']]
            if key[0] == 1972 and '238' not in pair:
                continue
            games[r['game_id']] = key
            for cid, n in zip(pair, ['home_club_name', 'away_club_name']):
                clubs[key, cid].add('mecz')
                if r[n]:
                    names.setdefault(cid, r[n])
    for r in records(raw / 'dcaribou' / 'appearances.csv.gz'):
        key = games.get(r['game_id'])
        if key:
            squads.add((*key, r['player_club_id'], r['player_id']))
    return clubs, names, squads


def save_clubs(root, catalogue, clubs, names, squads):
    cols = ['sb_competition_id', 'sb_season_id', 'sb_competition_name', 'sb_season_name',
            'country_name', 'club_id', 'club_name', 'source', 'tm_competition_codes']
    rows = []
    for (key, cid), evidence in sorted(clubs.items()):
        r = catalogue[key]
        rows.append([*key, r['competition_name'], r['season_name'], r['country_name'], cid,
                     names.get(cid, ''), '+'.join(sorted(evidence)), TM_CODES[key[0]]])
    export(root / 'indeks' / 'kluby_sezony.csv.gz', cols, rows)
    export(root / 'indeks' / 'kadra_ligosezonu.csv.gz',
           ['sb_competition_id', 'sb_season_id', 'club_id', 'player_id'], sorted(squads))


def historical_transfers(file, team_field):
    """Reconstruct dated club spells from transfers."""
    by_player = defaultdict(dict)
    for r in records(file):
        date, club = r['transfer_date'], r[team_field]
        if not date or date > LIMIT or not club:
            continue
        day = by_player[r['player_id']]
        day[date] = club if day.get(date, club) == club else ''
    return {p: sorted(days.items()) for p, days in by_player.items()}


def load_values(db, raw):
    from bisect import bisect_right
    reference, next_day = {}, {}
    db.execute('''CREATE TABLE prices(player TEXT, day TEXT, euro INTEGER, club TEXT,
               league TEXT, method TEXT, source TEXT, PRIMARY KEY(player, day, euro)) WITHOUT ROWID''')
    db.execute('''CREATE TABLE reconciled(player TEXT, date_salimt TEXT, date_dcaribou TEXT,
               euro_salimt INTEGER, euro_dcaribou INTEGER)''')
    db.execute('''CREATE TABLE stays(player TEXT,club TEXT,start TEXT,last TEXT)''')
    archives = [('dcaribou', 'player_valuations.csv.gz', 'date', 'market_value_in_eur',
                 'transfers.csv.gz', 'to_club_id'),
                ('salimt', 'player_market_value.csv', 'date_unix', 'value',
                 'transfer_history.csv', 'to_team_id')]
    duplicate = ''' ON CONFLICT(player,day,euro) DO UPDATE SET
                         club=CASE WHEN prices.method='przypisanie_archiwum' AND
                              excluded.method='transfer_salimt' THEN excluded.club ELSE prices.club END,
                         method=CASE WHEN prices.method='przypisanie_archiwum' AND
                              excluded.method='transfer_salimt' THEN excluded.method ELSE prices.method END,
                         source=CASE WHEN prices.source=excluded.source THEN prices.source
                                     ELSE 'dcaribou+salimt' END'''
    for label, file, date_field, value_field, trans, team_field in archives:
        transfers = historical_transfers(raw / label / trans, team_field)
        # Bound open spells by the source snapshot date.
        cap = '2025-09-11' if label == 'salimt' else LIMIT
        def stays():
            for pid,moves in transfers.items():
                for i,(start,cid) in enumerate(moves):
                    if start > cap or not cid:
                        continue
                    end = cap if i+1 == len(moves) else min(cap, (date.fromisoformat(moves[i+1][0])-timedelta(days=1)).isoformat())
                    yield pid,cid,start,end
        db.executemany('INSERT INTO stays VALUES (?,?,?,?)', stays())
        def stream():
            for r in records(raw / label / file):
                day, player = r[date_field], r['player_id']
                if not day or day > LIMIT or not r[value_field]:
                    continue
                value = int(float(r[value_field]))
                # The two archives sometimes differ by one day.
                # Require the same player ID and a fee within one euro.
                if label == 'dcaribou':
                    reference[player,day] = value
                else:
                    if day not in next_day:
                        next_day[day] = (date.fromisoformat(day)+timedelta(days=1)).isoformat()
                    for candidate in (day,next_day[day]):
                        price = reference.get((player,candidate))
                        if price is not None and abs(price-value) <= 1:
                            db.execute('INSERT INTO reconciled VALUES (?,?,?,?,?)',
                                       (player,day,candidate,value,price))
                            day,value = candidate,price
                            break
                moves = transfers.get(player, [])
                n = bisect_right(moves, (day, '\uffff')) - 1
                club = moves[n][1] if n >= 0 else ''
                if label == 'dcaribou':
                    upstream = r['current_club_id']
                    method = 'transfer_dcaribou' if club and club == upstream else 'przypisanie_archiwum'
                    club = upstream
                else:
                    method = 'transfer_salimt' if club else 'brak'
                yield player, day, value, club, r.get('player_club_domestic_competition_id',''), method, label
        db.executemany('INSERT INTO prices VALUES (?,?,?,?,?,?,?)'+duplicate, stream())
    db.execute('CREATE INDEX prices_day ON prices(day)')
    db.execute('CREATE INDEX prices_club ON prices(club,day)')
    db.execute('CREATE INDEX stays_club ON stays(club,start,last)')
    db.execute('''CREATE VIEW values_with_flags AS SELECT p.*,
               CASE WHEN euro=0 THEN 1 ELSE 0 END AS zero_value,
               COUNT(*) OVER (PARTITION BY player,day)>1 AS conflicting_value FROM prices p''')


def load_absences(db, raw):
    db.execute('''CREATE TABLE abs(player TEXT, season TEXT, reason TEXT, start TEXT, until TEXT,
               days TEXT, games TEXT, censored INTEGER, source TEXT,
               PRIMARY KEY (player, season, reason, start, until, days, games, censored)) WITHOUT ROWID''')
    missing, later = Counter(), Counter()
    for file in ['player_injuries.csv','player_injuries_updated_20260929.csv']:
        def stream():
            for r in records(raw / 'salimt' / file):
                start, end = r['from_date'], r['end_date']
                if not start:
                    missing[file] += 1
                    continue
                if start > LIMIT:
                    later[file] += 1
                    continue
                # Exclude absence duration learned after the cutoff.
                censored = int(not end or end > LIMIT)
                yield (r['player_id'],r['season_name'],r['injury_reason'],start,
                       '' if censored else end,'' if censored else r['days_missed'],
                       '' if censored else r['games_missed'],censored,file)
        sql = '''INSERT INTO abs VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT DO UPDATE SET
                 source=CASE WHEN source=excluded.source THEN source ELSE 'obie_kopie' END'''
        db.executemany(sql, stream())
    return missing, later


def create_outputs(root, catalogue, clubs, squads, db):
    out = root / 'do_2026-06-30'
    price_header = ['player_id','date','market_value_in_eur','club_id','league_code_source',
                    'club_method','source','zero_value','conflicting_value_same_day']
    injury_header = ['player_id','season_name','reason','from_date','end_date','days_missed',
                     'games_missed','right_censored','source']
    export(out/'wyceny.csv.gz',price_header,db.execute('SELECT * FROM values_with_flags'))
    export(root/'indeks'/'uzgodnione_wyceny.csv.gz',
           ['player_id','date_salimt','date_dcaribou','value_salimt','value_dcaribou'],
           db.execute('SELECT * FROM reconciled'))
    # Prefer the newer version of revised source records.
    db.execute("""CREATE VIEW current_abs AS SELECT * FROM abs WHERE source<>'player_injuries.csv'""")
    export(out/'absencje.csv.gz',injury_header,db.execute('SELECT * FROM current_abs'))
    export(root/'indeks'/'absencje_tylko_w_starszej_wersji.csv.gz',injury_header,
           db.execute("SELECT * FROM abs WHERE source='player_injuries.csv'"))

    windows = [(*key,r['first_match'],min(r['last_match'],LIMIT)) for key,r in catalogue.items()
               if r['first_match'] and r['first_match'] <= LIMIT]
    db.execute('CREATE TABLE windows(comp INTEGER, season INTEGER, first TEXT, last TEXT, PRIMARY KEY(comp,season))')
    db.executemany('INSERT INTO windows VALUES (?,?,?,?)',windows)
    db.execute('CREATE TABLE roster(comp INTEGER, season INTEGER, player TEXT, PRIMARY KEY(comp,season,player)) WITHOUT ROWID')
    db.executemany('INSERT OR IGNORE INTO roster VALUES (?,?,?)', ((c,s,p) for c,s,_,p in squads))
    db.execute('CREATE TABLE teams(comp INTEGER, season INTEGER, club TEXT, PRIMARY KEY(comp,season,club)) WITHOUT ROWID')
    db.executemany('INSERT INTO teams VALUES (?,?,?)', ((*key,club) for key,club in clubs))
    db.execute('''CREATE TABLE scoped(comp INTEGER, season INTEGER, player TEXT, day TEXT, euro INTEGER,
               in_squad INTEGER, club_transfer INTEGER, PRIMARY KEY(comp, season, player, day, euro)) WITHOUT ROWID''')
    db.execute('''INSERT INTO scoped
        SELECT r.comp,r.season,p.player,p.day,p.euro,1,0
        FROM roster r JOIN windows w USING(comp,season)
        JOIN prices p ON p.player=r.player AND p.day BETWEEN w.first AND w.last''')
    # Include players linked to eligible clubs by documented transfers.
    # Current club alone cannot establish historical membership.
    db.execute('''INSERT INTO scoped
        SELECT t.comp,t.season,p.player,p.day,p.euro,0,1
        FROM teams t JOIN windows w USING(comp,season)
        JOIN prices p ON p.club=t.club AND p.day BETWEEN w.first AND w.last
        WHERE p.method IN ('transfer_salimt','transfer_dcaribou')
        ON CONFLICT DO UPDATE SET club_transfer=1''')
    scoped_query='''SELECT s.comp,s.season,p.*,p.euro=0,s.in_squad,s.club_transfer,
        (SELECT COUNT(*) FROM prices p2 WHERE p2.player=p.player AND p2.day=p.day)>1
        FROM scoped s JOIN prices p USING(player,day,euro)'''
    export(out/'wyceny_w_oknach_statsbomb.csv.gz',
           ['sb_competition_id','sb_season_id']+price_header[:8]+
           ['in_competition_season_squad','club_from_transfer_in_competition','conflicting_value_same_day'],
           db.execute(scoped_query))
    db.execute('''CREATE TABLE people AS SELECT * FROM roster UNION SELECT comp,season,player FROM scoped
        UNION SELECT t.comp,t.season,st.player FROM teams t JOIN windows w USING(comp,season)
        JOIN stays st ON t.club=st.club AND st.start<=w.last AND st.last>=w.first WHERE t.comp<>55''')
    db.execute('CREATE UNIQUE INDEX people_key ON people(comp,season,player)')
    db.execute('CREATE TABLE relevant AS SELECT DISTINCT player FROM people')
    db.execute('CREATE UNIQUE INDEX relevant_key ON relevant(player)')
    export(out/'historia_wycen_uczestnikow.csv.gz',price_header,db.execute(
        'SELECT v.* FROM values_with_flags v JOIN relevant USING(player)'))
    export(out/'historia_absencji_uczestnikow.csv.gz',injury_header,db.execute(
        'SELECT a.* FROM current_abs a JOIN relevant USING(player)'))
    persons = {r[0] for r in db.execute('SELECT player FROM relevant')}
    identifiers = {}
    for r in records(root/'raw'/'salimt'/'player_profiles.csv'):
        pid = r['player_id']
        if pid in persons:
            identifiers[pid] = [re.sub(r' \(\d+\)$', '', r['player_name']),r['date_of_birth'],
                                r['citizenship'],'','']
    for r in records(root/'raw'/'dcaribou'/'players.csv.gz'):
        pid = r['player_id']
        if pid in persons:
            identifiers.setdefault(pid,['','','','',''])
            identifiers[pid][3:] = [r['name'],r['date_of_birth'][:10]]
    export(root/'indeks'/'identyfikatory_pilkarzy.csv.gz',
           ['player_id','name_salimt','date_of_birth_salimt','citizenship_salimt',
            'name_dcaribou','date_of_birth_dcaribou'],
           ([pid,*identifiers.get(pid,['','','','',''])] for pid in sorted(persons,key=int)))
    summary = {tuple(r[:2]):r[2:] for r in db.execute('''SELECT comp,season,COUNT(*),
        COUNT(DISTINCT player),MIN(day),MAX(day) FROM scoped GROUP BY comp,season''')}
    counts = {tuple(r[:2]):r[2:] for r in db.execute('''SELECT comp,season,COUNT(DISTINCT player),
        COUNT(DISTINCT CASE WHEN EXISTS(SELECT 1 FROM prices p WHERE p.player=people.player AND p.day<=w.last)
        THEN player END) FROM people JOIN windows w USING(comp,season) GROUP BY comp,season''')}
    teams = Counter(key for key,c in clubs)
    rows = []
    for key,r in sorted(catalogue.items()):
        has_window = bool(r['first_match'] and r['first_match'] <= LIMIT)
        n_teams = teams[key]
        n_people, ever = counts.get(key,(0,0))
        total, n_values_players, first, last = summary.get(key,(0,0,'',''))
        if not has_window:
            state = 'brak_meczu_do_daty_granicznej'
        elif not n_teams:
            state = 'brak_uczestnikow_w_archiwach'
        elif not total:
            state = 'brak_wyceny_w_oknie_meczow'
        else:
            state = 'znaleziono_wyceny'
        rows.append([*key,r['competition_name'],r['country_name'],r['season_name'],r['first_match'],
                     r['last_match'],min(r['last_match'],LIMIT) if has_window else '',
                     TM_CODES.get(key[0],''),n_teams,n_people,ever,total,n_values_players,first,last,state])
    export(root/'indeks'/'pokrycie_statsbomb.csv',
           ['sb_competition_id','sb_season_id','competition_name','country_name','season_name',
            'first_match_sb','last_match_sb','effective_end','tm_codes','teams_found','players_identified',
            'players_with_a_value_by_end','value_rows_in_window','players_with_a_value_in_window',
            'earliest_value_in_window','latest_value_in_window','status'],rows)
    print(dict(Counter(r[-1] for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--katalog', type=Path, default=BASE/'Transfermarkt')
    parser.add_argument('--katalog-sb', type=Path,
                        default=BASE/'StatsBomb'/'indeks'/'ligi_sezony.csv')
    parser.add_argument('--mecze-sb', type=Path,
                        default=BASE/'StatsBomb'/'indeks'/'kluby_mecze_do_2026-06-30.csv')
    args = parser.parse_args()
    root, raw = args.katalog, args.katalog/'raw'
    catalogue,sb_teams = catalog(args.katalog_sb,args.mecze_sb)
    clubs,names,squads = competition_members(catalogue,raw)
    clubs,names,squads = match_clubs(root,sb_teams,clubs,names,squads)
    save_clubs(root,catalogue,clubs,names,squads)
    with tempfile.TemporaryDirectory(dir=root) as tmp, sqlite3.connect(Path(tmp)/'dane.sqlite') as db:
        load_values(db,raw)
        missing,later = load_absences(db,raw)
        create_outputs(root,catalogue,clubs,squads,db)
        counts = [(*r,) for r in db.execute('SELECT source,COUNT(*),COUNT(DISTINCT player),MIN(day),MAX(day) FROM prices GROUP BY source')]
        export(root/'indeks'/'wyceny_wedlug_zrodla.csv',
               ['source','rows','players','min_date','max_date'], counts)
        export(root/'indeks'/'absencje_pominiete.csv', ['filename','brak_daty_poczatku','start_po_granicy'],
               [(f,missing[f],later[f]) for f in sorted(set(missing)|set(later))])
    print(f'Zapisano zbiór i raport pokrycia w {root}')


if __name__ == '__main__':
    main()
