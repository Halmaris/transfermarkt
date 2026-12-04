"""Select eligible EA competition, club and player records."""
import argparse
import csv
import gzip
import io
import re
import unicodedata
import zipfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'private/data'
CUTOFF = '2026-06-30'
# EA league IDs distinguish identical league names.
EA_TO_SB = dict(zip((1, 10, 16, 17, 189, 19, 20, 308, 317, 319, 32, 338, 39, 4, 41, 50,
                     53, 54, 56, 63, 64, 66, 68, 349),
                    (77, 6, 7, 8, 80, 9, 10, 13, 78, 76, 84, 111, 44, 46, 88, 51,
                     11, 42, 75, 60, 1522, 38, 85, 108)))
LABELS = {'1A Pro League': 4, '3F Superliga': 1, 'Allsvenskan': 56, 'Brack Super League': 189,
          'CSSL': 189, 'Bundesliga': 19, 'Bundesliga 2': 20, 'Eliteserien': 41,
          'Eredivisie': 10, 'Hellas Liga': 63, 'LALIGA EA SPORTS': 53, 'LALIGA HYPERMOTION': 54,
          'Liga Hrvatska': 317, 'Liga Portugal': 308, "Ligue 1 McDonald's": 16,
          'Ligue 2 BKT': 17, 'MLS': 39, 'Magyar Liga': 64, 'PKO BP Ekstraklasa': 66,
          'Premier League': 13, 'Championship': 14, 'EFL Championship': 14, 'EFL League One': 60,
          'EFL League Two': 61, 'Serie A TIM': 31, 'Serie A Enilive': 31, 'Serie A': 31,
          'Ö. Bundesliga': 80, '3. Liga': 2076, 'Ukrayina Liha': 332, 'SSE Airtricity PD': 65,
          'Finnliiga': 322, 'Liga Cyprus': 318, 'Liga Azerbaijan': 313, 'K League 1': 83,
          'ROSHN Saudi League': 350, 'CSL': 2012, 'A-League': 351, 'Scottish Prem': 50, 'Serie BKT': 32, 'Trendyol Süper Lig': 68, 'Česká Liga': 319}
# World Cup exports use their own league names.
JUNE_LABELS = {'La Liga 2': 54, 'Segunda División': 54, 'Major League Soccer': 39, 'Uruguayan Primera División': 338, 'La Liga': 53, 'Ligue 1': 16, 'Ligue 2': 17, '2. Bundesliga': 20,
               'Primeira Liga': 308, 'Scottish Premiership': 50, 'Belgian Pro League': 4,
               'Ekstraklasa': 66, 'Süper Lig': 68, 'Super Lig': 68, **LABELS}
# Publication snapshots can repeat launch ratings.
# Keep one panel observation from the March and April FC26 releases.
FILES = [
    ('fifa23', '{gender}_players.csv', '', 'aktualizacja_gry'),
    ('fifa23_march', 'players_basic.csv', '', 'aktualizacja_gry'),
    ('fifa23_april8', 'player_data.csv', '', 'aktualizacja_gry'),
    ('fifa23_april20', 'player_data_full.csv', '', 'aktualizacja_gry'),
    ('fc24', '{gender}_players.csv', '', 'aktualizacja_gry'),
    ('fc24_ea_oct', '{gender}_players.csv', '2023-10-09', 'publikacja_katalogu_EA'),
    ('fc24_march', 'player-data-full.csv', '2024-03-24', 'publikacja_SoFIFA_240033'),
    ('fc25_launch', '{gender}_players.csv', '2024-09-26', 'publikacja_katalogu_EA'),
    ('fc25_june', 'player-data-full-2025-june.csv', '', 'aktualizacja_gry'),
    ('fc25_august', 'new-players-data-full.csv', '', 'aktualizacja_gry'),
    ('fc26_launch', 'FC26_20250921.csv', '', 'aktualizacja_gry'),
    ('fc26_march', 'ea_fc26_players.csv', '2026-03-18', 'publikacja_katalogu_EA'),
    ('fc26_april', 'EAFC26-Women.csv', '2026-04-02', 'publikacja_katalogu_EA'),
    ('fc26_wc_june', 'verified_changes.csv', '2026-06-17', 'odczyt_katalogu_EA_kadrowicze'),
]
OUT = ['source', 'date', 'date_type', 'gender', 'ea_player_id', 'name', 'club', 'club_id',
       'league', 'ea_league_id', 'overall', 'potential', 'pace', 'shooting', 'passing', 'dribbling',
       'defending', 'physical', 'dob', 'position', 'sb_ligosezony', 'sposoby_powiazania']
COLUMNS = [
    ('player_id', 'profile_id', 'ID', 'id', 'url', 'URL', 'image'), ('long_name', 'full_name', 'Name', 'commonName', 'player_name'),
    ('club_name', 'Team', 'team', 'Club'), ('club_team_id', 'club_id'), ('league_name', 'club_league_name', 'League', 'leagueName', 'league_label'),
    ('league_id', 'club_league_id'), ('overall', 'overall_rating', 'OVR', 'overallRating', 'Overall'), ('potential',),
    ('pace', 'PAC', 'pac', 'Pace'), ('shooting', 'SHO', 'sho', 'Shooting'), ('passing', 'PAS', 'pas', 'Passing'), ('DRI', 'dri', 'dribbling', 'Dribbling'),
    ('defending', 'DEF', 'def', 'Defending'), ('physic', 'physical', 'PHY', 'phy', 'Physicality'), ('dob', 'birthdate', 'birth_date'), ('player_positions', 'positions', 'Position', 'position')]


@lru_cache(maxsize=10000)
def norm(s):
    """Normalize names before matching."""
    s = unicodedata.normalize('NFKD', s.casefold().replace('ł', 'l').replace('ø', 'o'))
    return ' '.join(re.findall(r'[^\W_]+', ''.join(c for c in s if not unicodedata.combining(c))))


def read_rows(path):
    op = gzip.open if path.suffix == '.gz' else open
    with op(path, 'rt', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def write_rows(path, header, data):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(data)


def select(root):
    sb = root / 'StatsBomb/indeks'
    out = root / 'FIFA/indeks'
    out.mkdir(parents=True, exist_ok=True)
    audits = sorted(sb.glob('audyt_uprawnien_*.csv'))
    audit = {(r['competition_id'], r['season_id']): r for r in read_rows(audits[-1])}
    # Prefer observed match participants when available.
    by_team = defaultdict(set)
    by_season = defaultdict(set)
    resolved = set()
    mpath = sb / 'kluby_mecze_do_2026-06-30.csv'
    for path in ([mpath] if mpath.exists() else sorted(sb.glob('kluby_mecze_tymek*.csv'))):
        for r in read_rows(path):
            k = r['competition_id'], r['season_id']
            if r['match_date'] > CUTOFF:
                continue
            if k not in audit:
                audit[k] = dict(r, first_match=r['match_date'], last_match=r['match_date'])
            if path == mpath:
                if k not in resolved:
                    audit[k]['first_match'] = audit[k]['last_match'] = r['match_date']
                audit[k]['first_match'] = min(audit[k]['first_match'], r['match_date'])
                audit[k]['last_match'] = max(audit[k]['last_match'], r['match_date'])
            resolved.add(k)
            by_season[k].add(r['team_name'])
            by_team[norm(r['team_name'])].add((k, 'klub_SB'))
    club_file = root / 'Transfermarkt/indeks/kluby_sezony.csv.gz'
    if club_file.exists():
        teams = list(read_rows(club_file))
        ids = defaultdict(set)
        for r in teams:
            ids[norm(r['club_name'])].add(r['club_id'])
        for r in teams:
            k = r['sb_competition_id'], r['sb_season_id']
            n = norm(r['club_name'])
            if k not in resolved and k in audit and n and len(ids[n]) == 1:
                by_season[k].add(r['club_name'])
                by_team[n].add((k, 'klub_TM'))
    # Use league or club ID to resolve equal club names.
    countries = {ea: next((r['country_name'] for r in audit.values() if r['competition_id'] == str(sb_id)), '')
                 for ea, sb_id in EA_TO_SB.items()}
    countries.update({13:'England',14:'England',60:'England',61:'England',31:'Italy',80:'Austria',
        2076:'Germany',332:'Ukraine',65:'Republic of Ireland',322:'Finland',318:'Cyprus',313:'Azerbaijan',
        83:'South Korea',350:'Saudi Arabia',2012:'China',351:'Australia',335:'Chile',336:'Colombia',
        337:'Paraguay',353:'Argentina',2017:'Bolivia',2018:'Ecuador',2019:'Venezuela',2020:'Peru',
        330:'Romania',7:'Brazil',2013:'United Arab Emirates',2149:'India'})
    europe = {'England','Italy','Austria','Germany','Ukraine','Republic of Ireland','Finland','Cyprus','Azerbaijan',
              'Czech Republic','Belgium','Denmark','Netherlands','France','Spain','Norway','Sweden','Scotland',
              'Greece','Switzerland','Hungary','Poland','Portugal','Croatia','Türkiye','Romania','Slovakia'}
    team_countries = defaultdict(set)
    name_countries = defaultdict(set)
    for repo, member in [('fc24','male_players.csv'),('fc25_june','player-data-full-2025-june.csv'),
                         ('fc26_launch','FC26_20250921.csv')]:
        archive = root / 'FIFA/raw' / (repo + '.zip')
        if not archive.exists():
            continue
        with zipfile.ZipFile(archive) as z, z.open(member) as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding='utf-8-sig')):
                lid = (row.get('league_id') or row.get('club_league_id') or '').split('.')[0]
                cid = (row.get('club_id') or row.get('club_team_id') or '').split('.')[0]
                c = countries.get(int(lid)) if lid.isdigit() else ''
                if c and cid and row['club_name']:
                    team_countries[cid].add(c)
                    name_countries[norm(row['club_name'])].add(c)
    nations = { (norm(r['team_name']), (r['competition_id'], r['season_id']))
               for r in (read_rows(mpath) if mpath.exists() else ())
               if r['competition_id'] == '55' }
    keys = {k for k, r in audit.items() if r['first_match'] and r['first_match'] <= CUTOFF}
    genders = {audit[k]['competition_gender'] for k in keys}
    dates_by_key = defaultdict(set)
    clubs_by_key = defaultdict(set)
    ids_by_key = defaultdict(set)
    types_by_key = defaultdict(set)
    rows_by_key = defaultdict(int)
    archive_counts = []
    all_dates = set()

    @lru_cache(maxsize=2000)
    def active(d, gender):
        return {k for k in keys if audit[k]['competition_gender'] == gender
                and audit[k]['first_match'] <= d <= min(audit[k]['last_match'], CUTOFF)}

    @lru_cache(maxsize=2000)
    def national_teams(d, gender):
        a = active(d, gender)
        return {n:k for n,k in nations if k in a}

    @lru_cache(maxsize=120000)
    def match(d, gender, league, club, cid):
        a = active(d, gender)
        comp = str(EA_TO_SB.get(league, ''))
        methods = {k: 'liga_EA' for k in a if k[0] == comp and gender == 'male'}
        cname = norm(club)
        country = countries.get(league)
        plausible = {country} if country else team_countries.get(cid.split('.')[0], set()) or name_countries.get(cname, set())
        for k, method in by_team.get(cname, ()):
            dest = audit[k]['country_name']
            compatible = ((len(plausible) == 1 and dest in plausible)
                          or (dest == 'Europe' and len(plausible) == 1 and bool(plausible & europe)))
            if k in a and k[0] != '55' and compatible:
                methods.setdefault(k, method)
        return sorted(methods.items())

    for source, filename, fixed, kind in FILES:
        p = root / 'FIFA/raw' / (source + '.zip')
        if not p.exists():
            continue
        with zipfile.ZipFile(p) as z:
            for gender in sorted(genders):
                if gender == 'female' and source in {'fifa23_march','fifa23_april8','fifa23_april20','fc24_march','fc25_august','fc25_june', 'fc26_launch', 'fc26_march', 'fc26_wc_june'}:
                    continue
                if source == 'fc26_april' and gender == 'male':
                    continue
                name = filename.format(gender=gender)
                if name not in z.namelist():
                    continue
                output = out / f'{source}_{gender}.csv.gz'
                tmp = output.with_suffix('.tmp')
                seen = set()
                selected = total = 0
                dates = set()
                unique = set()
                stats = {}
                stats_head = []
                delimiter = '|' if source == 'fifa23_march' else ','
                if source == 'fifa23_march':
                    rr = csv.reader(io.TextIOWrapper(z.open('players_stats.csv'), encoding='utf-8-sig'), delimiter='|')
                    stats_head = next(rr)
                    stats = {a[0]: a[1:] for a in rr if a}
                with z.open(name) as f, gzip.open(tmp, 'wt', compresslevel=2, encoding='utf-8', newline='') as dst:
                    reader = csv.reader(io.TextIOWrapper(f, encoding='utf-8-sig'), delimiter=delimiter)
                    h = next(reader)
                    writer = csv.writer(dst)
                    idx = [next((h.index(s) for s in group if s in h), -1) for group in COLUMNS]
                    # Keep original field names with the raw_ prefix.
                    extra = [i for i, field in enumerate(h) if field and
                             (i not in idx or field in {'url', 'dribbling'}
                              or (source == 'fifa23_april8' and field in {'overall_rating', 'potential'}))
                             and field != 'Unnamed: 0']
                    writer.writerow([*OUT, *['raw_' + h[i] for i in extra], *['raw_stat_' + a for a in stats_head[1:]]])
                    dateidx = next((h.index(s) for s in ['fifa_update_date', 'update_as_of','date','version_date','version'] if s in h), -1)
                    version = h.index('fifa_version') if 'fifa_version' in h else -1
                    isurl = idx[0] >= 0 and h[idx[0]] in {'url', 'URL'}
                    isimage = idx[0] >= 0 and h[idx[0]] == 'image'
                    nation_keys = (h.index('nation_team_id'), h.index('nationality_name')) if 'nation_team_id' in h and 'nationality_name' in h else None
                    for r in reader:
                        if not r:
                            continue
                        if source == 'fc24' and r[version].split('.')[0] != '24':
                            continue
                        total += 1
                        d = fixed or r[dateidx]
                        if not d or d > CUTOFF:
                            continue
                        dates.add(d)
                        if not active(d, gender):
                            continue
                        club = r[idx[2]]
                        league = r[idx[4]] if idx[4] >= 0 else ''
                        lid = int(float(r[idx[5]])) if idx[5] >= 0 and r[idx[5]] else (JUNE_LABELS if source == 'fc26_wc_june' else LABELS).get(league)
                        m = match(d, gender, lid, club, r[idx[3]] if idx[3] >= 0 else '')
                        if nation_keys and r[nation_keys[0]] and national_teams(d, gender):
                            k = national_teams(d, gender).get(norm(r[nation_keys[1]]))
                            if k:
                                m = m + [(k, 'kadra_EA_SB')]
                        if not m:
                            continue
                        v = [r[i].strip() if i >= 0 else '' for i in idx]
                        if source in {'fc25_june', 'fc25_august','fc24_march','fifa23_april8','fifa23_april20'}:
                            v[11] = ''  # Raw dribbling is an individual skill, distinct from DRI.
                        if source == 'fifa23_april8':
                            # Decode 84+1 as a current rating of 84.
                            v[6:8] = [re.sub(r'(?<=\d)[+-]\d+$','',x) for x in v[6:8]]
                        if isurl:
                            v[0] = v[0].rstrip('/').split('/')[-1]
                        if isimage:
                            img_id = re.search(r'/players/(\d{3})/(\d{3})/',v[0])
                            v[0] = str(int(img_id[1]+img_id[2])) if img_id else ''
                        if not v[1] and 'firstName' in h:
                            v[1] = (r[h.index('firstName')] + ' ' + r[h.index('lastName')]).strip()
                        v[5] = lid or ''
                        uid = v[0] or '|'.join((r[1], v[1], club))
                        if source in {'fifa23_march','fifa23_april8','fifa23_april20','fc24_march','fc25_june','fc25_august'}:
                            if uid in unique:
                                continue
                            unique.add(uid)
                        # World Cup releases lack EA IDs. Keep the local key.
                        for k, method in m:
                            rows_by_key[k] += 1
                            dates_by_key[k].add(d)
                            clubs_by_key[k].add(norm(club))
                            ids_by_key[k].add((gender, uid))
                            types_by_key[k].add(method + '+' + kind)
                        writer.writerow([source,d,kind,gender,*v,'|'.join(':'.join(k) for k, _ in m),
                                         '|'.join(v for _, v in m), *[r[i] for i in extra], *stats.get(v[0], [''] * max(0, len(stats_head)-1))])
                        seen.add(uid)
                        selected += 1
                tmp.replace(output)
                all_dates.update(dates)
                archive_counts.append((source, gender, total, selected, len(seen), len(dates), min(dates, default=''), max(dates, default='')))
                print(source, gender, total, selected, flush=True)
    write_rows(out / 'liczebnosci_archiwow.csv',
               ['source','gender','rows_read','rows_selected','players_selected','dates_in_raw','first_date','last_date'], archive_counts)
    coverage = []
    for k, r in sorted(audit.items(), key=lambda x: (x[1]['country_name'], x[1]['competition_name'], x[1]['season_name'])):
        dates = dates_by_key[k]
        if k not in keys:
            status = 'poza_zakresem_lub_brak_dat'
        elif dates:
            status = 'odnaleziono_oceny'
        elif not any(r['first_match'] <= d <= min(CUTOFF,r['last_match']) for d in all_dates):
            status = 'brak_odczytu_w_oknie_meczow'
        else:
            status = 'brak_dopasowan_ligi_lub_uczestnikow'
        coverage.append([*k,r['competition_name'],r['season_name'],r['country_name'],r['first_match'],
                         r['last_match'],len(by_season[k]),len(clubs_by_key[k]),len(ids_by_key[k]),
                         rows_by_key[k],len(dates),min(dates,default=''),max(dates,default=''),
                         '|'.join(sorted(types_by_key[k])),status])
    write_rows(out / 'pokrycie_statsbomb.csv', ['competition_id','season_id','competition_name','season_name','country',
        'first_match','last_match','clubs_in_reference','club_names_matched','player_keys','player_observations',
        'dates','first_EA','last_EA','methods','status'], coverage)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    select(parser.parse_args().root)
