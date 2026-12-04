"""Read competition extracts, identify appearances and match players to Transfermarkt squads."""

import csv
import fcntl
import gzip
import hashlib
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv

# Identify each event extract by its uncompressed content.


@contextmanager
def source_stream(path, member):
    if member:
        with zipfile.ZipFile(path) as archive, archive.open(member) as handle:
            yield handle
    else:
        with Path(path).open('rb') as handle:
            yield handle


def source_key(path, member=''):
    # Hash uncompressed CSV bytes so archived and loose seasons agree.
    digest=hashlib.sha256()
    with source_stream(path,member) as handle:
        for block in iter(lambda:handle.read(2**20),b''):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def lock_season(folder, key):
    locks=folder/'.locks'
    locks.mkdir(parents=True,exist_ok=True)
    with (locks/('_'.join(map(str,key))+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN)


# Identify appearances from events and match players to Transfermarkt squads.


ROOT = Path(__file__).resolve().parents[1] / 'private/data'
END = '2026-06-30'
COLS = ['match_id', 'team.id', 'player.id', 'player.name', 'type.name',
        'substitution.replacement.id', 'substitution.replacement.name']
KEYS = ['match_id', 'sb_team_id', 'sb_player_id', 'sb_name']


def rows(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        yield from csv.DictReader(f)


def save(path, cols, records):
    temp = path.with_name(path.name + '.part')
    with (gzip.open(temp, 'wt', encoding='utf-8', newline='')
          if path.suffix == '.gz' else temp.open('w', encoding='utf-8', newline='')) as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(records)
    temp.replace(path)


def norm(s):
    s = s.lower().translate(str.maketrans({'ł':'l','ø':'o','đ':'d','ð':'d','ß':'ss','ı':'i'}))
    s = ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c))
    return ' '.join(re.findall(r'[^\W_]+', s, re.UNICODE))


def extract_events(stream):
    # A substitution on counts as an appearance. A card alone may belong to a reserve.
    persons = set()
    reader = pacsv.open_csv(stream, read_options=pacsv.ReadOptions(block_size=8*1024**2),
                            convert_options=pacsv.ConvertOptions(include_columns=COLS,
                                column_types={v:pa.string() for v in COLS}))
    for batch in reader:
        df = batch.to_pandas()
        # Use Own Goal Against to attribute the event to the correct team.
        actors = df.loc[(df['player.id'] != '') & (~df['type.name'].isin(
            ['Bad Behaviour','Starting XI','Tactical Shift','Own Goal For'])), COLS[:4]].drop_duplicates()
        subs = df.loc[(df['type.name'] == 'Substitution') & (df[COLS[5]] != ''),
                      [COLS[0],COLS[1],COLS[5],COLS[6]]].drop_duplicates()
        for part in (actors, subs):
            persons.update(part.itertuples(index=False, name=None))
    return persons


def aliases(root):
    names = defaultdict(set)
    for r in rows(root/'Transfermarkt/indeks/identyfikatory_pilkarzy.csv.gz'):
        names[r['player_id']].update(filter(None, (norm(r['name_salimt']),norm(r['name_dcaribou']))))
    for r in rows(root/'Transfermarkt/raw/salimt/player_profiles.csv'):
        if r['player_id'] in names and r['name_in_home_country']:
            names[r['player_id']].add(norm(r['name_in_home_country']))
    for r in rows(root/'Transfermarkt/raw/dcaribou/players.csv.gz'):
        if r['player_id'] in names and r['first_name'] and r['last_name']:
            names[r['player_id']].add(norm(r['first_name']+' '+r['last_name']))
    return names


def match_calendar(root, end):
    dates, expected = {}, defaultdict(set)
    for row in rows(root/'StatsBomb/indeks/kluby_mecze_do_2026-06-30.csv'):
        if row['match_date'] <= end:
            key = row['competition_id'], row['season_id']
            dates[row['match_id']] = row['match_date']
            expected[key].add(row['match_id'])
    return dates, expected


def from_manifest(path):
    # Preserve the archived competition scope when newer seasons are present.
    return [((r['competition_id'],r['season_id']),
             path.parent/'sb_wystepy_zrodlowe'/r['extracted_file'], r['event_source'])
            for r in rows(path)]


def actor_cache(cache, key, path, member, token):
    target=cache/('_'.join(key)+'_aktor_v2_'+token+'.csv.gz')
    with lock_season(cache,key):
        if not target.exists():
            with source_stream(path,member) as handle:
                people=extract_events(handle)
            save(target,KEYS,sorted(people))
    return target


def scan(root, archive, out, workers, dates, expect):
    idx = root/'StatsBomb/indeks'
    cache = out/'sb_wystepy_zrodlowe'
    cache.mkdir(exist_ok=True)
    catalog = list(rows(idx/'ligi_sezony.csv'))
    archives = [x for x in (root/'StatsBomb/zdarzenia.zip', archive) if x is not None and x.is_file()]
    items = {}
    for f in archives:
        with zipfile.ZipFile(f) as z:
            for i in z.infolist():
                items.setdefault(Path(i.filename).name, (f, i.filename, str(i.CRC)))
    tasks = []
    for r in catalog:
        key = r['competition_id'],r['season_id']
        name = r['event_file']
        if not name or key not in expect:
            continue
        path = root/'StatsBomb/sezony'/name
        src = None
        if path.is_file():
            stat = path.stat()
            src = (path, '', f'{stat.st_size}_{stat.st_mtime_ns}')
        else:
            src = items.get(name) or items.get(name.split('_',2)[-1])
        if src:
            tasks.append((key, *src))
    def process(task):
        key,path,member,_ = task
        token=source_key(path,member)
        cached=actor_cache(cache,key,path,member,token)
        return key, cached, str(path) + (':'+member if member else ''), token
    tasks.sort(key=lambda t: not any('2025-07-01'<=dates[m]<='2025-12-31' for m in expect[t[0]]))
    resolved = []
    with ThreadPoolExecutor(workers) as pool:
        for n, result in enumerate(pool.map(process,tasks),1):
            resolved.append(result)
            key,file,source,token = result
            print(f'{n}/{len(tasks)} {file.name}', flush=True)
    save(out/'statsbomb_manifest_zrodel.csv',['competition_id','season_id','event_source','source_token','extracted_file'],
         ((*key,src,token,file.name) for key,file,src,token in resolved))
    return [(key,file,src) for key,file,src,token in resolved]


def link(root, out, dates, expect, sources):
    idx = root/'Transfermarkt/indeks'
    lookup = {(r['sb_competition_id'],r['sb_season_id'],r['sb_team_id']):r['tm_club_id']
              for r in rows(idx/'mapowanie_klubow_statsbomb.csv') if r['tm_club_id']}
    by_club = defaultdict(set)
    for r in rows(idx/'kadra_ligosezonu.csv.gz'):
        by_club[r['sb_competition_id'],r['sb_season_id'],r['club_id']].add(r['player_id'])
    names = aliases(root)
    full, short = defaultdict(set), defaultdict(set)
    for ctx, roster in by_club.items():
        for pid in roster:
            for name in names[pid]:
                if not name:continue
                full[ctx,name].add(pid)
                parts = name.split()
                # Retain complete first and last name tokens in short aliases.
                if len(parts)>=2 and min(len(parts[0]),len(parts[-1]))>=3:
                    short[ctx,(parts[0],parts[-1])].add(pid)
    apps, candidates, via = defaultdict(set), defaultdict(set), {}
    counted, provenance = {}, {}
    for key,file,source in sources:
        mids=set()
        for r in rows(file):
            mid=r['match_id']
            if mid not in expect[key]:continue
            team, sid = r['sb_team_id'],r['sb_player_id']
            if not sid or not team:continue
            mids.add(mid)
            club=lookup.get((*key,team),'')
            app=(key,mid,club,sid)
            apps[app].add(r['sb_name'])
        counted[key]=mids
        provenance[key]=source
    clubs_at_match = defaultdict(set)
    for key,mid,club,sid in apps: clubs_at_match[mid,sid].add((key,club))
    excluded = {k for k,v in clubs_at_match.items() if len(v)>1}
    for (key,mid,club,sid), sbnames in apps.items():
        if (mid,sid) in excluded:continue
        ctx=(*key,club)
        for name in map(norm,sbnames):
            exact=full.get((ctx,name),set())
            if exact:
                candidates[sid].update(exact)
                if len(exact)==1: via[(sid,ctx)]='exact_alias'
                continue
            parts=name.split()
            if len(parts)<2:continue
            possible=short.get((ctx,(parts[0],parts[-1])),set())
            if len(possible)==1:
                candidates[sid].update(possible)
                via.setdefault((sid,ctx),'full_first_and_surname')
    unamb={sid:next(iter(tm)) for sid,tm in candidates.items() if len(tm)==1}
    inverse=Counter(unamb.values())
    union=[(key,mid,club,sid,unamb[sid],via.get((sid,(*key,club)),'cross_season_confirmed_id'))
           for key,mid,club,sid in apps if (mid,sid) not in excluded and sid in unamb and inverse[unamb[sid]]==1]
    if len({(mid,tm) for _,mid,club,sid,tm,_ in union})!=len(union):
        raise ValueError('Rozbieżne przypisanie klubu lub identyfikatora w tym samym meczu.')
    save(out/'statsbomb_tm.csv.gz',['tm_id','sb_player_id','sb_date','match_id','club_id','competition_id','season_id','link_method'],
        ((tm,sid,dates[mid],mid,club,*key,meth) for key,mid,club,sid,tm,meth in sorted(union)))
    save(out/'statsbomb_brak_powiazania.csv.gz',['competition_id','season_id','match_id','club_id','sb_player_id','sb_names','candidate_tm_ids','match_club_conflict'],
        ((*key,mid,club,sid,' | '.join(sorted(a)), ' | '.join(sorted(candidates[sid])),int((mid,sid) in excluded))
         for (key,mid,club,sid),a in apps.items() if (mid,sid) in excluded or sid not in unamb or inverse[unamb[sid]]!=1))
    h2=lambda day:'2025-07-01'<=day<='2025-12-31'
    save(out/'statsbomb_pokrycie_wystepow.csv',['competition_id','season_id','source','expected_matches','found_matches','expected_h2_2025','found_h2_2025'],
        ((*key,provenance.get(key,''),len(game),len(counted.get(key,set())),sum(h2(dates[m]) for m in game),
          sum(h2(dates[m]) for m in counted.get(key,set()))) for key,game in expect.items()))
    print('Wszystkie występy:',len(apps),'z TM:',len(union),'osoby:',len({v[4] for v in union}),flush=True)
    h2apps=[a for a in apps if h2(dates[a[1]])]
    h2mapped=[a for a in union if h2(dates[a[1]])]
    print('H2 2025:',len(h2apps),len(h2mapped),len({a[4] for a in h2mapped}), 'metody:',Counter(a[-1] for a in union),flush=True)
