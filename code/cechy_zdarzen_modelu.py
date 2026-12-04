"""Aggregate StatsBomb events into player windows and match sequences."""
import argparse
import bisect
import csv
import time
import zipfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
from pamiec_zdarzen_sb import lock_season


ROOT = Path(__file__).resolve().parents[1] / 'private/data'
VERSION = 'v4'
KEY = ['match_id', 'team', 'sid']
R = {
    'id':'id', 'index':'idx', 'period':'period', 'ElapsedTime':'clock', 'match_id':'match_id',
    'team.id':'team', 'player.id':'sid', 'position.id':'position', 'type.name':'event',
    'substitution.replacement.id':'sub', 'foul_committed.card.name':'fcard',
    'bad_behaviour.card.name':'bcard',
    'location.x':'x', 'location.y':'y', 'carry.end_location.x':'cx','carry.end_location.y':'cy',
    'pass.end_location.x':'px','pass.end_location.y':'py','possession':'poss','possession_team.id':'poss_team',
    'pass.outcome.name':'pout', 'pass.assisted_shot_id':'assistid',
    'pass.shot_assist':'shotassist', 'pass.goal_assist':'goalassist', 'pass.length':'length',
    'shot.statsbomb_xg':'xg', 'shot.type.name':'shot_type', 'shot.outcome.name':'shot_out',
    'shot.gk_save_difficulty_xg':'psxg', 'pass.pass_success_probability':'xp',
    'obv_total_net':'obv', 'dribble.outcome.name':'dribble_out', 'duel.type.name':'duel',
    'duel.outcome.name':'duel_out', 'interception.outcome.name':'int_out',
    'ball_recovery.recovery_failure':'recovery_fail', 'goalkeeper.type.name':'gktype',
}
NUM = {'idx','period','clock','match_id','team','sid','position','sub','x','cx','px',
       'y','cy','py','poss','poss_team','length','xg','psxg','xp','obv'}
MANDATORY = {'id','idx','period','clock','match_id','team','sid','position','event','sub',
             'pout','assistid','shot_type','shot_out','x','cx','px','length','gktype'}
ROLE = ['gk','def','mid','att']
ADMIN = {'Starting XI','Tactical Shift','Half Start','Half End','Substitution','Bad Behaviour',
         'Injury Stoppage','Player Off','Player On'}
# Retain counts and per-90 rates.
METRIC = {
    'passes':('wspolne','Podania z ustalonym wynikiem','podania'),
    'passes_complete':('wspolne','Celne podania','podania'),
    'xpass_expected':('wspolne','Suma xPass dla podań z oszacowaniem i znanym wynikiem','oczekiwane podania'),
    'xpass_evaluated':('wspolne','Podania z oszacowaniem xPass i znanym wynikiem','podania'),
    'xpass_surplus':('wspolne','Suma wyniku podania (0/1) minus xPass na ocenionych podaniach','podania'),
    'obv':('wspolne','Suma netto On-Ball Value dla zdarzeń z oszacowaniem','OBV'),
    'obv_actions':('wspolne','Liczba zdarzeń z oszacowaniem OBV','zdarzenia'),
    'obv_pass':('wspolne','Suma OBV podań z oszacowaniem','OBV'),
    'obv_carry':('pole','Suma OBV prowadzeń z oszacowaniem','OBV'),
    'obv_pass_actions':('wspolne','Podania z oszacowaniem OBV','podania'),
    'obv_carry_actions':('pole','Prowadzenia z oszacowaniem OBV','prowadzenia'),
    'shots_np':('pole','Strzały z wyłączeniem karnego i serii jedenastek','strzały'),
    'goals_np':('pole','Gole z wyłączeniem karnego i serii jedenastek','gole'),
    'npxg':('pole','Suma xG strzałów bez rzutów karnych','xG'),
    'key_passes':('pole','Podania asystujące przy strzale (w tym asysty bramkowe)','podania'),
    'xa':('pole','Suma xG strzałów bezpośrednio po podaniu, łączenie po ID strzału','xG'),
    'prog_pass':('pole','Celne podania przesuwające piłkę co najmniej o 10 jednostek osi x w stronę bramki','podania'),
    'prog_carry':('pole','Prowadzenia przesuwające piłkę co najmniej o 10 jednostek osi x w stronę bramki','prowadzenia'),
    'box_pass':('pole','Celne podania z miejsca poza polem karnym przeciwnika do jego wnętrza','podania'),
    'box_carry':('pole','Prowadzenia z miejsca poza polem karnym przeciwnika do jego wnętrza','prowadzenia'),
    'opp_possessions':('wspolne','Posiadania rywala nakładające się na przebieg gry zawodnika','posiadania'),
    'dribbles_won':('pole','Udane dryblingi','dryblingi'),
    'pressures':('pole','Presje','presje'),
    'tackles_won':('pole','Zwycięskie pojedynki typu Tackle','pojedynki'),
    'interceptions':('pole','Przechwyty o wyniku Won lub Success','przechwyty'),
    'recoveries':('pole','Odzyskania bez oznaczenia niepowodzenia','odzyskania'),
    'blocks':('pole','Zdarzenia typu Block','bloki'),
    'clearances':('pole','Wybicia','wybicia'),
    'gk_saves':('bramka','Obronione strzały (także karne, poza serią jedenastek)','obrony'),
    'gk_conceded':('bramka','Zdarzenia bramkarskie Goal/Penalty Conceded; bez samobójczych','gole'),
    'gk_psxg':('bramka','Suma save difficulty xG strzałów celnych przeciw jedynemu rozpoznanemu bramkarzowi drużyny','xG'),
    'gk_goals_prevented':('bramka','Suma save difficulty xG minus gole z tych samych strzałów celnych','gole'),
    'gk_on_target':('bramka','Strzały rywali z wynikiem Saved, Saved To Post lub Goal','strzały'),
    'gk_on_target_saved':('bramka','Celne strzały rywali z wynikiem Saved lub Saved To Post','obrony'),
    'gk_sweeps':('bramka','Wyjścia bramkarza typu Keeper Sweeper','wyjścia'),
    'gk_claims':('bramka','Zdarzenia bramkarskie Collected/Claim','interwencje'),
    'gk_punches':('bramka','Piąstkowania','interwencje'),
    'gk_long_pass':('bramka','Podania bramkarza o długości co najmniej 30 jednostek SB i znanym wyniku','podania'),
    'gk_long_complete':('bramka','Celne długie podania bramkarza','podania'),
}
RATIOS = {'pass_completion':('passes_complete','passes','wspolne','Celność podań'),
          'xpass_over_expected':('xpass_surplus','xpass_evaluated','wspolne','Średni wynik minus xPass'),
          'gk_long_accuracy':('gk_long_complete','gk_long_pass','bramka','Celność długiej dystrybucji'),
          'gk_save_rate':('gk_on_target_saved','gk_on_target','bramka','Odsetek obronionych strzałów celnych')}
COVER = ['minutes','npxg','xa','obv','xpass_surplus','gk_psxg']
TREND = ['npxg','xa','obv','gk_goals_prevented']
WIN = {'Won','Success','Success In Play','Success Out'}
POSS_STATS = ['pressures','interceptions','recoveries','tackles_won']
GK_SAVE = {'Shot Saved','Penalty Saved','Penalty Saved To Post','Shot Saved To Post','Shot Saved Off Target'}
ON_TARGET = {'Goal','Saved','Saved To Post'}


@contextmanager
def raw_file(root, source):
    if '.zip:' in source:
        path, member = source.split('.zip:', 1)
        with zipfile.ZipFile(path+'.zip') as archive, archive.open(member) as handle:
            yield handle
    elif Path(source).is_file():
        with Path(source).open('rb') as handle:
            yield handle
    else:
        with zipfile.ZipFile(root/'StatsBomb/zdarzenia.zip') as archive:
            names = [n for n in archive.namelist() if Path(n).name == Path(source).name]
            if len(names) != 1:
                raise ValueError(f'Nie znaleziono jednoznacznego źródła {source}')
            with archive.open(names[0]) as handle:
                yield handle


def put_parquet(df, path):
    tmp = path.with_suffix('.part')
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def stints(actors, clocks, controls, possessions):
    # Infer starters from events because the flat feed omits Starting XI lists.
    # Include stoppage time and exclude Player Off to Player On intervals.
    entrants = defaultdict(set)
    for person, events in controls.items():
        if any(typ=='entry' for _,_,typ in events):
            entrants[person[:2]].add(person[2])
    participants = defaultdict(set)
    for game,team,pid in actors:
        participants[game,team].add(pid)
    result = []
    for (game,team), players in participants.items():
        starters = players - entrants[game,team]
        end = clocks.get(game)
        reliable = len(starters)==11 and end is not None and 30*60 <= end <= 165*60
        poss=possessions.get((game,team))
        for pid in players:
            start = pid in starters
            mins = np.nan
            exposures = np.nan
            if reliable:
                on_since = 0. if start else None
                played = 0.
                intervals = []
                for _, when, typ in sorted(controls.get((game,team,pid),())):
                    if not 0 <= when <= end:
                        reliable_player = False
                        break
                    if typ in ('entry','return'):
                        if on_since is None: on_since = when
                    elif on_since is not None:
                        played += when-on_since
                        intervals.append((on_since,when))
                        on_since = None
                else:
                    reliable_player = True
                if reliable_player:
                    played += end - on_since if on_since is not None else 0.
                    if on_since is not None: intervals.append((on_since,end))
                    if 0 <= played <= end:
                        mins = played/60.
                        if poss is not None:
                            hit=np.zeros(len(poss),dtype=bool)
                            for left,right in intervals:
                                if left < right: hit|=(poss[:,1]>=left)&(poss[:,0]<right)
                            exposures=hit.sum()
            result.append((game,team,pid,float(start) if reliable else np.nan,mins,exposures))
    return pd.DataFrame(result, columns=KEY+['started','minutes','opp_possessions'])


def extract(root, source):
    with raw_file(root,source) as handle:
        header = next(csv.reader([handle.readline().decode('utf-8-sig')]))
    seen = {R[k] for k in header if k in R}
    if MANDATORY-seen:
        raise ValueError(f'{source}: brak pól podstawowych {sorted(MANDATORY-seen)}')
    schema = {k:pa.float64() if v in NUM else pa.string() for k,v in R.items()}
    opt = pacsv.ConvertOptions(column_types=schema, include_columns=list(R),
                               include_missing_columns=True, strings_can_be_null=True)
    grouped, shots, assisted, spells = [], [], [], []
    controls, clocks, keepers = defaultdict(list), {}, defaultdict(set)
    with raw_file(root,source) as handle:
        reader = pacsv.open_csv(handle,read_options=pacsv.ReadOptions(block_size=16*1024**2,use_threads=False),
                                convert_options=opt)
        for batch in reader:
            d = batch.to_pandas().rename(columns=R)
            d = d.loc[d.period.le(4)]
            # Period boundaries can create possessions without on-field actions.
            live=d.loc[~d.event.isin(ADMIN)]
            spells.append(live.groupby(['match_id','poss','poss_team'],sort=False).clock.agg(['min','max']))
            half = d.loc[d.event.eq('Half End')].groupby('match_id')['clock'].max()
            for game, clock in half.items(): clocks[game]=max(clocks.get(game,0),clock)
            red = d.fcard.isin(['Red Card','Second Yellow']) | d.bcard.isin(['Red Card','Second Yellow'])
            special = d.loc[d.event.isin(['Substitution','Player On','Player Off'])|red]
            for a in special.itertuples():
                if a.event=='Substitution':
                    controls[a.match_id,a.team,a.sub].append((a.idx,a.clock,'entry'))
                    typ = 'exit'
                else:
                    typ = 'return' if a.event=='Player On' else 'exit'
                controls[a.match_id,a.team,a.sid].append((a.idx,a.clock,typ))
            actor = d.sid.notna() & d.team.notna() & ~d.event.isin(['Bad Behaviour','Starting XI','Tactical Shift','Own Goal For'])
            d = d.loc[actor]
            typ = d.event
            count = d[KEY].copy()
            pass_ = typ.eq('Pass'); known = pass_ & ~d.pout.isin(['Unknown'])
            complete = known & d.pout.isna()
            xp = known & d.xp.between(0,1)
            shot = typ.eq('Shot'); nonpen = shot & d.shot_type.notna() & d.shot_type.ne('Penalty')
            assist = pass_ & (d.assistid.notna()|d.shotassist.eq('TRUE')|d.goalassist.eq('TRUE'))
            gk = d.position.eq(1)
            for game,team,pid in d.loc[gk,KEY].drop_duplicates().itertuples(index=False,name=None):
                keepers[game,team].add(pid)
            shots.append(d.loc[shot,['match_id','team','id','xg','psxg','shot_out']])
            assisted.append(d.loc[assist,KEY+['assistid']])
            count['passes'] = known
            count['passes_complete'] = complete
            count['xpass_evaluated'] = xp
            count['xpass_expected'] = d.xp.where(xp,0)
            count['xpass_surplus'] = complete.astype(float).sub(d.xp).where(xp,0)
            count['obv'] = d.obv.fillna(0)
            count['obv_actions'] = d.obv.notna()
            for label,action in [('pass',pass_),('carry',typ.eq('Carry'))]:
                count['obv_'+label] = d.obv.where(action,0).fillna(0)
                count['obv_'+label+'_actions'] = action & d.obv.notna()
                count['_no_obv_'+label] = action & d.obv.isna()
            count['shots_np'] = nonpen
            count['goals_np'] = nonpen & d.shot_out.eq('Goal')
            count['npxg'] = d.xg.where(nonpen,0).fillna(0)
            count['_bad_npxg'] = (nonpen & d.xg.isna()) | (shot & d.shot_type.isna())
            count['key_passes'] = assist
            count['prog_pass'] = complete & d.px.sub(d.x).ge(10)
            count['_bad_pp'] = complete & (d.px.isna()|d.x.isna())
            count['prog_carry'] = typ.eq('Carry') & d.cx.sub(d.x).ge(10)
            count['_bad_pc'] = typ.eq('Carry') & (d.cx.isna()|d.x.isna())
            in_box=d.x.ge(102)&d.y.between(18,62)
            count['box_pass']=complete & ~in_box & d.px.ge(102)&d.py.between(18,62)
            count['box_carry']=typ.eq('Carry') & ~in_box & d.cx.ge(102)&d.cy.between(18,62)
            count['_bad_box_pass']=complete & (d.x.isna()|d.y.isna()|d.px.isna()|d.py.isna())
            count['_bad_box_carry']=typ.eq('Carry') & (d.x.isna()|d.y.isna()|d.cx.isna()|d.cy.isna())
            count['dribbles_won'] = typ.eq('Dribble') & d.dribble_out.eq('Complete')
            count['pressures'] = typ.eq('Pressure')
            count['tackles_won'] = typ.eq('Duel') & d.duel.eq('Tackle') & d.duel_out.isin(WIN)
            count['interceptions'] = typ.eq('Interception') & d.int_out.isin(WIN)
            count['recoveries'] = typ.eq('Ball Recovery') & ~d.recovery_fail.eq('TRUE')
            count['blocks'] = typ.eq('Block')
            count['clearances'] = typ.eq('Clearance')
            count['gk_saves'] = d.gktype.isin(GK_SAVE)
            count['gk_conceded'] = d.gktype.isin(['Goal Conceded','Penalty Conceded'])
            count['gk_sweeps'] = d.gktype.eq('Keeper Sweeper')
            count['gk_claims'] = d.gktype.isin(['Collected','Claim'])
            count['gk_punches'] = d.gktype.eq('Punch')
            long_ = known & gk & d.length.ge(30)
            count['gk_long_pass'] = long_
            count['gk_long_complete'] = long_ & complete
            midfield=d.position.between(9,16)|d.position.between(18,20)
            attack=d.position.eq(17)|d.position.between(21,25)
            for role, test in zip(ROLE,(gk,d.position.between(2,8),midfield,attack)):
                count['_'+role] = test
            grouped.append(count.groupby(KEY,sort=False).sum())
    # Include substitutes who entered without touching the ball.
    agg = pd.concat(grouped).groupby(level=KEY,sort=False).sum()
    actors = set(agg.index)
    actors.update(k for k,ev in controls.items() if pd.notna(k[2]) and any(t=='entry' for _,_,t in ev))
    clubs = defaultdict(set)
    for game,team,pid in actors: clubs[game,pid].add(team)
    actors = {k for k in actors if len(clubs[k[0],k[2]])==1}
    agg = agg.reindex(pd.MultiIndex.from_tuples(sorted(actors),names=KEY)).fillna(0).reset_index()
    poss_times=pd.concat(spells).groupby(level=[0,1,2]).agg({'min':'min','max':'max'}).reset_index()
    invalid=set(poss_times.loc[poss_times.duplicated(['match_id','poss'],keep=False),'match_id'])
    by_owner={(game,club):v[['min','max']].to_numpy() for (game,club),v in poss_times.groupby(['match_id','poss_team'])}
    possessions={}
    for game,teamlist in agg.groupby('match_id').team.unique().items():
        if len(teamlist)==2 and game not in invalid:
            home,away=teamlist
            possessions[game,home]=by_owner.get((game,away))
            possessions[game,away]=by_owner.get((game,home))
    agg = agg.merge(stints(actors,clocks,controls,possessions),on=KEY,how='left',validate='1:1')
    agg['game_minutes']=agg.match_id.map(clocks)/60
    agg['game_minutes']=agg.game_minutes.where(agg.game_minutes.between(30,165))
    weights = agg[['_'+r for r in ROLE]].to_numpy()
    agg['role'] = np.where(weights.max(axis=1)>0,np.array(ROLE)[weights.argmax(axis=1)],'')
    allshots = pd.concat(shots,ignore_index=True)
    assists = pd.concat(assisted,ignore_index=True)
    if not allshots.id.is_unique: raise ValueError('Powtórzone ID strzału w pliku '+source)
    xg_map = allshots.dropna(subset=['xg']).set_index('id').xg
    assists['xa'] = assists.assistid.map(xg_map)
    assists['_missing_assist'] = assists.xa.isna()
    xa=assists.groupby(KEY,sort=False)[['xa','_missing_assist']].sum()
    agg=agg.join(xa,on=KEY)
    agg['xa']=agg.xa.fillna(0).mask(agg._missing_assist.fillna(False).astype(bool))
    agg['npxg']=agg.npxg.mask(agg._bad_npxg.gt(0))
    agg['prog_pass']=agg.prog_pass.mask(agg._bad_pp.gt(0))
    agg['prog_carry']=agg.prog_carry.mask(agg._bad_pc.gt(0))
    agg['box_pass']=agg.box_pass.mask(agg._bad_box_pass.gt(0))
    agg['box_carry']=agg.box_carry.mask(agg._bad_box_carry.gt(0))
    # Distinguish zero observed events from unavailable fields.
    xg_matches=set(allshots.loc[allshots.xg.notna(),'match_id'])
    for k in ('xa','npxg'): agg.loc[~agg.match_id.isin(xg_matches),k]=np.nan
    xp_matches=set(agg.loc[agg.xpass_evaluated.gt(0),'match_id'])
    for k in ('xpass_expected','xpass_evaluated','xpass_surplus'):
        agg.loc[~agg.match_id.isin(xp_matches) | (agg.passes.gt(0)&agg.xpass_evaluated.eq(0)),k]=np.nan
    agg.loc[agg.obv_actions.eq(0),'obv']=np.nan
    obv_matches=set(agg.loc[agg.obv_actions.gt(0),'match_id'])
    agg.loc[~agg.match_id.isin(obv_matches),'obv_actions']=np.nan
    for label in ('pass','carry'):
        scored='obv_'+label+'_actions'
        no_model=(agg[scored].eq(0)&agg['_no_obv_'+label].gt(0))|~agg.match_id.isin(obv_matches)
        agg['obv_'+label]=agg['obv_'+label].mask(no_model)
        agg[scored]=agg[scored].mask(no_model)
    # Assign post-shot xG only when the facing goalkeeper is identifiable.
    # Keep direct goalkeeper statistics after substitutions.
    on=allshots.loc[allshots.shot_out.isin(ON_TARGET)].copy()
    on['goals']=on.shot_out.eq('Goal')
    on['missing']=on.psxg.isna()
    on['shots']=1
    gk_shots=on.groupby(['match_id','team'])[['psxg','goals','missing','shots']].sum()
    teams=agg.groupby('match_id').team.unique().to_dict()
    ps_matches=set(on.loc[on.psxg.notna(),'match_id'])
    gk_minutes=agg.loc[agg.role.eq('gk')].set_index(KEY).minutes.to_dict()
    ps={}
    for (game,team),pids in keepers.items():
        rivals=[club for club in teams[game] if club!=team]
        if len(pids)!=1 or len(rivals)!=1: continue
        person=game,team,next(iter(pids))
        if not np.isclose(gk_minutes.get(person,np.nan)*60,clocks.get(game,np.nan),atol=0.05): continue
        opp=(game,rivals[0])
        val=gk_shots.loc[opp] if opp in gk_shots.index else None
        sot,goals=(0,0) if val is None else (val['shots'],val['goals'])
        psxg=np.nan
        if game in ps_matches and (val is None or not val['missing']):
            psxg=0. if val is None else val['psxg']
        ps[person]=(psxg,psxg-goals,sot,sot-goals)
    ps_frame=pd.DataFrame([(*key,*value) for key,value in ps.items()],
                          columns=KEY+['gk_psxg','gk_goals_prevented','gk_on_target','gk_on_target_saved'])
    agg=agg.merge(ps_frame,on=KEY,how='left',validate='1:1')
    optional={'dribbles_won':'dribble_out','tackles_won':'duel_out','interceptions':'int_out'}
    for k,col in optional.items():
        if col not in seen: agg[k]=np.nan
    for name,(group,_,_) in METRIC.items():
        if group=='bramka': agg.loc[agg.role.ne('gk'),name]=np.nan
    return agg[KEY+['role','started','minutes','game_minutes']+list(METRIC)]


def feature_cache(root, cache, key, source, token):
    target=cache/('_'.join(map(str,key))+'_'+str(token)+'_'+VERSION+'.parquet')
    with lock_season(cache,key):
        if not target.exists():
            put_parquet(extract(root,source),target)
    return target


def match_features(root, proba, out, manifest):
    cache = out/'cache_mecze_sb'
    cache.mkdir(parents=True,exist_ok=True)
    pieces=[]
    for i, row in enumerate(manifest.itertuples(),1):
        key=row.competition_id,row.season_id
        start=time.monotonic()
        path=feature_cache(root,cache,key,row.event_source,row.source_token)
        if time.monotonic()-start>1:
            print(f'{i}/{len(manifest)}: {key} ({time.monotonic()-start:.0f} s)',flush=True)
        pieces.append(path)
    app=pd.read_csv(proba/'statsbomb_tm.csv.gz',usecols=['tm_id','sb_player_id','sb_date','match_id','competition_id','season_id','club_id'])
    joined,durations=[],[]
    app_by={k:v for k,v in app.groupby(['competition_id','season_id'])}
    for row,path in zip(manifest.itertuples(),pieces):
        block=app_by.get((row.competition_id,row.season_id))
        features=pd.read_parquet(path)
        durations.append(features[['match_id','game_minutes']].drop_duplicates())
        if block is None: continue
        features=features.drop(columns='team').rename(columns={'sid':'sb_player_id'})
        candidates=['match_id','sb_player_id']
        features=features.merge(block[candidates],on=candidates,how='inner',validate='m:1')
        joined.append(block.merge(features,on=['match_id','sb_player_id'],how='left',validate='1:1',indicator=True))
    all_games=pd.concat(joined,ignore_index=True)
    if set(zip(all_games.tm_id,all_games.match_id))!=set(zip(app.tm_id,app.match_id)):
        raise ValueError('Manifest pomija rozgrywki występujące w indeksie StatsBomb–Transfermarkt.')
    duration=pd.concat(durations).drop_duplicates()
    if duration.match_id.duplicated().any(): raise ValueError('Sprzeczny czas meczu w katalogu.')
    return all_games,duration.set_index('match_id').game_minutes


def club_minutes(root, panel, appearances, durations, as_of=None):
    # Compute share only for a confirmed, unchanged club throughout the window.
    # Include club matches the player missed in the denominator.
    maps=pd.read_csv(root/'Transfermarkt/indeks/mapowanie_klubow_statsbomb.csv',
                     usecols=['sb_team_id','tm_club_id']).dropna().drop_duplicates()
    maps=maps.loc[~maps.sb_team_id.duplicated(keep=False)&~maps.tm_club_id.duplicated(keep=False)]
    calendar=pd.read_csv(root/'StatsBomb/indeks/kluby_mecze_do_2026-06-30.csv',
                         usecols=['match_id','team_id','match_date']).drop_duplicates()
    if as_of: calendar=calendar.loc[calendar.match_date.le(as_of)]
    calendar=calendar.merge(maps,left_on='team_id',right_on='sb_team_id',validate='m:1')
    day=pd.to_datetime(calendar.match_date)
    calendar['t']=day.dt.year.astype(str)+np.where(day.dt.month.le(6),'-06-30','-12-31')
    calendar=calendar.loc[(pd.to_datetime(calendar.t)-day).dt.days.lt(180)].copy()
    calendar['minutes']=calendar.match_id.map(durations)
    g=calendar.groupby(['tm_club_id','t'])
    denominator=g.minutes.sum(min_count=1).where(g.minutes.count()==g.size()).to_dict()
    observed=appearances.groupby(['tm_id','t']).club_id.unique().to_dict()
    # After 1 September 2025 require corroborating transfer and appearance data.
    cutoff='2025-09-01'
    tm=root/'Transfermarkt/raw/dcaribou'
    moves=pd.read_csv(root/'Transfermarkt/raw/salimt/transfer_history.csv',
                       usecols=['player_id','transfer_date','to_team_id'],dtype={'transfer_date':str})
    newer=pd.read_csv(tm/'transfers.csv.gz',usecols=['player_id','transfer_date','to_club_id'])
    newer=newer.rename(columns={'to_club_id':'to_team_id'})
    if as_of:
        moves=moves.loc[moves.transfer_date.le(as_of)]
        newer=newer.loc[newer.transfer_date.le(as_of)]
    first_known=newer.groupby('player_id').transfer_date.min().to_dict()
    moves=pd.concat([moves.loc[moves.transfer_date.le(cutoff)],newer],ignore_index=True)
    moves=moves.loc[moves.player_id.isin(panel.tm_id)&moves.transfer_date.notna()].drop_duplicates()
    matches=pd.read_csv(tm/'games.csv.gz',usecols=['game_id','competition_type','home_club_goals','date'])
    if as_of: matches=matches.loc[matches.date.le(as_of)]
    league_games=matches.loc[matches.competition_type.eq('domestic_league') & matches.home_club_goals.notna(),
                             ['game_id','date']]
    recent=[]
    use=['player_id','player_club_id','game_id','date','minutes_played']
    for part in pd.read_csv(tm/'appearances.csv.gz',usecols=use,chunksize=200000):
        frame=part.loc[part.player_id.isin(panel.tm_id)&part.date.ge('2025-07-01')&part.minutes_played.gt(0)]
        if as_of: frame=frame.loc[frame.date.le(as_of)]
        frame=frame.merge(league_games,on=['game_id','date'],how='inner',validate='m:1')
        day=pd.to_datetime(frame.date)
        frame['t']=day.dt.year.astype(str)+np.where(day.dt.month.le(6),'-06-30','-12-31')
        frame=frame.loc[(pd.to_datetime(frame.t)-day).dt.days.lt(180)]
        recent.append(frame[['player_id','t','player_club_id']].drop_duplicates())
    evidence=pd.concat(recent).groupby(['player_id','t']).player_club_id.unique().to_dict()
    # Different destination clubs on the same date are ambiguous.
    row=moves.groupby(['player_id','transfer_date']).to_team_id
    history=row.first().where(row.nunique()==1).sort_index()
    history={pid:(v.index.get_level_values('transfer_date').tolist(),v.to_list())
             for pid,v in history.groupby(level=0)}
    out=[]
    for pid,t in panel[['tm_id','t']].itertuples(index=False,name=None):
        dates,clubs=history.get(pid,([],[]))
        i=bisect.bisect_right(dates,t)-1
        certified=np.nan
        if i>=0 and pd.notna(clubs[i]) and (pd.Timestamp(t)-pd.Timestamp(dates[i])).days>=179:
            club=clubs[i]
            registered=observed.get((pid,t),[])
            newer_club=evidence.get((pid,t),[])
            latest_ok=t<=cutoff or (first_known.get(pid,'9999')<=t and len(newer_club)==1 and newer_club[0]==club)
            if latest_ok and len(registered)==1 and registered[0]==club:
                certified=denominator.get((club,t),np.nan)
        out.append(certified)
    return pd.Series(out,index=pd.MultiIndex.from_frame(panel[['tm_id','t']]))


def half_tables(all_games, proba, root, durations):
    panel=pd.read_csv(proba/'panel_polroczny.csv.gz',usecols=['tm_id','t','mecze_sb','status'])
    panel=panel.loc[panel.status.eq('włączony')].copy()
    key=['tm_id','t']
    if panel.duplicated(key).any(): raise ValueError('Powtórzona para piłkarz–półrocze.')
    d=all_games.rename(columns={'sb_date':'match_date'})
    day=pd.to_datetime(d.match_date)
    d['t']=day.dt.year.astype(str)+np.where(day.dt.month.le(6),'-06-30','-12-31')
    d=d.merge(panel[key],on=key,validate='m:1')
    d['age_days']=(pd.to_datetime(d.t)-pd.to_datetime(d.match_date)).dt.days
    if d.age_days.min()<0 or d.age_days.max()>184: raise ValueError('Mecz poza oknem czasowym.')
    d['source_present']=d._merge.eq('both').astype(int)
    if d.duplicated(key+['match_id']).any(): raise ValueError('Powtórzony mecz zawodnika.')
    counted=d.groupby(key).size().reindex(pd.MultiIndex.from_frame(panel[key]),fill_value=0)
    if not np.array_equal(counted.to_numpy(),panel.mecze_sb.to_numpy()):
        raise ValueError('Liczba meczów w półroczu różni się od panelu.')
    for role in ROLE:
        # Unknown position is missing.
        d['role_'+role]=d.role.eq(role).astype(float).where(d.role.isin(ROLE))
    for name,(a,b,_,_) in RATIOS.items():
        d[name]=d[a].div(d[b].where(d[b]>0))
    for name in POSS_STATS: d[name+'_per100_opp']=100*d[name]/d.opp_possessions.where(d.opp_possessions>0)
    seqdocs={}
    def seqdoc(name,desc,unit,group='wspolne'):
        seqdocs['sb_'+name]=(group,desc,unit)
    seqdoc('age_days','Liczba dni od meczu do daty t','dni')
    seqdoc('source_present','Znaleziono zdarzenia zawodnika/zmianę w regulaminowych okresach meczu','0/1')
    seqdoc('minutes','Czas gry z doliczonym czasem i czasem dogrywki, bez serii rzutów karnych','minuty')
    seqdoc('started','Pierwszy skład z rekonstrukcji potwierdzonej dla 11 starterów drużyny','0/1')
    for role in ROLE: seqdoc('role_'+role,'Najczęstsza rola w zdarzeniach meczu: '+role,'0/1')
    for name,(grp,desc,unit) in METRIC.items(): seqdoc(name,desc,unit,grp)
    for name,(_,_,grp,desc) in RATIOS.items(): seqdoc(name,desc,'ułamek',grp)
    for name in POSS_STATS:
        seqdoc(name+'_per100_opp',METRIC[name][1]+' na 100 posiadań przeciwnika podczas pobytu na boisku',
               METRIC[name][2]+'/100 posiadań','pole')
    seq=d[key+['match_date','match_id']+[n[3:] for n in seqdocs]].copy()
    seq.columns=key+['match_date','match_id']+list(seqdocs)
    seq=seq.sort_values(key+['match_date','match_id']).reset_index(drop=True)
    # Use the last 180 days through the half-year origin.
    w=d.loc[d.age_days.lt(180)].copy()
    grp=w.groupby(key,sort=False)
    ix=pd.MultiIndex.from_frame(panel[key])
    cols,docs={},{}
    def feature(name,series,desc,unit,group='wspolne'):
        cols['sb_'+name]=series.reindex(ix)
        docs['sb_'+name]=(group,desc,unit)
    size=grp.size()
    feature('mecze_180',size.reindex(ix,fill_value=0),'Występy z indeksu w ostatnich 180 dniach','mecze')
    feature('days_since_match',d.groupby(key).age_days.min(),'Dni od ostatniego rozegranego meczu półrocza','dni')
    feature('event_coverage',grp.source_present.mean(),'Udział występów z wierszem cech w 180 dniach','ułamek')
    summands=['minutes','started']+list(METRIC)
    def totals(frame):
        group=frame.groupby(key,sort=False)
        sums=group[summands].sum(min_count=1)
        return sums.where(group[summands].count().eq(group.size(),axis=0))
    sums=totals(w)
    minutes=sums.minutes.where(sums.minutes>0)
    feature('minutes_180',sums.minutes,'Łączny czas gry w 180 dniach','minuty')
    feature('starts_180',sums.started,'Łączna liczba występów w pierwszym składzie w 180 dniach','mecze')
    feature('start_share_180',sums.started/size,'Odsetek występów od pierwszej minuty w 180 dniach','ułamek')
    club=club_minutes(root,panel,w,durations)
    club_desc=('wszystkie mecze klubu w indeksie SB, pełny zapis czasu i niezmienny klub w całym oknie '
               'według TM; po 1.09.2025 dodatkowo transfery dcaribou i występ ligowy w tym samym klubie')
    feature('club_minutes_180',club,'Dostępne minuty drużyny; '+club_desc,'minuty')
    share=sums.minutes/club.where(club>0)
    if share.gt(1.000001).any(): raise ValueError('Udział minut przekracza czas gry klubu.')
    feature('club_minutes_share_180',share,'Udział rozegranych minut; '+club_desc,'ułamek')
    for role in ROLE:
        role_mins=w.minutes.mul(w['role_'+role])
        all_known=role_mins.notna().groupby([w.tm_id,w.t]).all()
        value=role_mins.groupby([w.tm_id,w.t]).sum(min_count=1).div(minutes).where(all_known)
        feature('role_'+role+'_minute_share',value,'Udział minut w meczach o dominującej roli '+role,'ułamek')
    for name in COVER:
        feature(name+'_coverage_180',grp[name].count()/size,'Udział meczów z dostępną miarą '+name,
                'ułamek',METRIC[name][0] if name in METRIC else 'wspolne')
    for name,(group,desc,unit) in METRIC.items():
        feature(name+'_180',sums[name],desc+'; suma w 180 dniach',unit,group)
        feature(name+'_p90',sums[name]*90/minutes,desc+'; suma na 90 minut',unit+'/90 min',group)
    for name,(a,b,group,desc) in RATIOS.items():
        feature(name+'_180',sums[a]/sums[b].where(sums[b]>0),desc+' w 180 dniach','ułamek',group)
    for name in POSS_STATS:
        feature(name+'_per100_opp',100*sums[name]/sums.opp_possessions.where(sums.opp_possessions>0),
                METRIC[name][1]+' na 100 posiadań rywala podczas gry zawodnika w 180 dniach',
                METRIC[name][2]+'/100 posiadań','pole')
    # Require exposure in both 90-day windows for intensity changes.
    a=w.loc[w.age_days.lt(90)]; b=w.loc[w.age_days.ge(90)]
    asum,bsum=totals(a),totals(b)
    feature('minutes_change_90',asum.minutes-bsum.minutes,
            'Minuty w ostatnich 90 dniach minus minuty we wcześniejszych 90 dniach (występ w obu)','minuty')
    for name in TREND:
        diff=90*(asum[name]/asum.minutes.where(asum.minutes>0)-bsum[name]/bsum.minutes.where(bsum.minutes>0))
        feature(name+'_p90_change_90',diff,'Różnica '+name+' na 90 min między kolejnymi oknami 90 dni',
                METRIC[name][2]+'/90 min',METRIC[name][0])
    agg=pd.DataFrame(cols,index=ix).reset_index().sort_values(key).reset_index(drop=True)
    return agg,seq,docs,seqdocs


def write_dict(path, values):
    frame=pd.DataFrame([(k,*v) for k,v in values.items()],columns=['field','group','opis','jednostka'])
    frame.to_csv(path,index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--proba',type=Path,help='Katalog panelu, występów i manifestu z tego samego przebiegu.')
    parser.add_argument('--out',type=Path,help='Katalog docelowy Parquetów, słowników i cache meczowego.')
    args=parser.parse_args()
    proba=args.proba or args.root/'Proba/po_pobraniu'
    out=args.out or args.root/'Modele/cechy'
    out.mkdir(parents=True,exist_ok=True)
    pa.set_cpu_count(1)
    before=time.monotonic()
    manifest=pd.read_csv(proba/'statsbomb_manifest_zrodel.csv')
    games,durations=match_features(args.root,proba,out,manifest)
    agg,sequence,docs,seqdocs=half_tables(games,proba,args.root,durations)
    for frame,path,dictionary,file in [(agg,'statsbomb.parquet',docs,'sb_slownik.csv'),
                                        (sequence,'mecze_statsbomb.parquet',seqdocs,'mecze_sb_slownik.csv')]:
        predictors=list(dictionary)
        if np.isinf(frame[predictors].to_numpy(dtype=float)).any():
            raise ValueError('Nieskończona wartość predyktora w '+path)
        frame[predictors]=frame[predictors].astype('float32')
        put_parquet(frame,out/path)
        write_dict(out/file,dictionary)
    print(f'{len(agg)} obserwacji, {len(sequence)} meczów piłkarzy. '
          f'{len(docs)} predyktorów 180-dniowych, {len(seqdocs)} pól meczowych, '
          f'{time.monotonic()-before:.0f} s.',flush=True)


if __name__=='__main__':
    main()
