"""Audit quotation rounds against domestic fixture rosters and score frozen forecasts."""

import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import CASE, DRAWS, KEY, NEW, ROLES, SEED, forecast, losses, intervals
from study_files import input_file
from tm_scope import TM_CODES
from types import SimpleNamespace

# Only regular domestic competitions identify a player's league at the origin.
DOMESTIC = [6, 7, 8, 9, 10, 11, 13, 38, 42, 44, 46, 51, 60, 75, 76, 77, 78, 80, 84,
            85, 88, 108, 111, 124, 249, 260, 357, 1035, 1522, 1848, 1985]
LEAGUES = {i: TM_CODES[i].split()[0] for i in DOMESTIC}
WINDOWS = [('2025-06-30', '2025-07-01', '2025-11-01', '2025-12-31'),
           ('2025-12-31', '2026-01-01', '2026-05-01', '2026-06-30')]


def club_rounds(root):
    calendar = pd.read_csv(root/'StatsBomb/indeks/kluby_mecze_do_2026-06-30.csv',
                           usecols=['competition_id', 'team_id', 'match_date'])
    links = pd.read_csv(root/'Transfermarkt/indeks/slownik_klubow_sb_tm.csv',
                        usecols=['sb_team_id', 'tm_club_id']).drop_duplicates()
    history = pd.read_csv(root/'Transfermarkt/do_2026-06-30/historia_wycen_uczestnikow.csv.gz',
                          usecols=['date', 'player_id', 'club_id', 'market_value_in_eur', 'conflicting_value_same_day'])
    history = history.loc[(history.market_value_in_eur > 0) & history.conflicting_value_same_day.eq(0)]
    reports = []
    for origin, start, final_months, end in WINDOWS:
        roster = calendar.loc[calendar.competition_id.isin(LEAGUES) & calendar.match_date.between(start,end),
                              ['competition_id','team_id']].drop_duplicates()
        roster = roster.merge(links, left_on='team_id', right_on='sb_team_id', how='left', validate='many_to_one')
        roster['league'] = roster.competition_id.map(LEAGUES)
        linked = roster.dropna(subset='tm_club_id')
        assert not linked.duplicated(['league','tm_club_id']).any()
        report = roster.groupby('league').agg(roster_clubs=('team_id','nunique'), linked_clubs=('tm_club_id','nunique'))
        counts = history.loc[history.date.between(final_months,end)].merge(linked,left_on='club_id',right_on='tm_club_id')
        counts = counts.groupby(['league','date','team_id']).player_id.nunique().rename('players').reset_index()
        for minimum in (5,10):
            daily = counts.loc[counts.players.ge(minimum)].groupby(['league','date']).agg(
                clubs=('team_id','nunique'), players=('players','sum')).reset_index()
            best = daily.sort_values(['clubs','players','date'],ascending=False).drop_duplicates('league').set_index('league')
            report = report.join(best[['date','clubs','players']].add_suffix('_'+str(minimum)))
        reports.append(report.assign(t=origin, endpoint=end).reset_index())
    return pd.concat(reports,ignore_index=True)


def origin_leagues(root, cohorts):
    appearances = pd.read_csv(root/'Proba/po_pobraniu/statsbomb_tm.csv.gz',usecols=['tm_id','sb_date','competition_id'])
    appearances = appearances.loc[appearances.competition_id.isin(LEAGUES) & appearances.sb_date.between('2025-01-01','2025-12-31')].copy()
    appearances['t'] = np.where(appearances.sb_date.le(WINDOWS[0][0]),WINDOWS[0][0],WINDOWS[1][0])
    appearances['domestic'] = appearances.competition_id.map(LEAGUES)
    latest = appearances.sb_date.eq(appearances.groupby(KEY).sb_date.transform('max'))
    last = appearances.loc[latest,KEY+['domestic']].drop_duplicates().drop_duplicates(KEY,keep=False)
    rows = []
    for role in ROLES:
        directory = root/NEW/'dane'/CASE/'zbiory'/role/'testowy'
        x = pd.read_csv(input_file(directory/'X_tm.csv.gz'),usecols=KEY+['tm_liga'])
        y = cohorts[CASE,role]['testowy'].reset_index()[KEY+['tm_wpis_w_polroczu_h']]
        x = y.merge(x, on=KEY, how='left',validate='one_to_one').merge(last,on=KEY,how='left',validate='one_to_one')
        x['league'] = x.tm_liga.fillna(x.domestic).fillna('unknown')
        x['assignment'] = np.select([x.tm_liga.notna(),x.domestic.notna()],['tm','domestic_match'],default='unknown')
        rows.append(x.assign(role=role,carried=1-x.tm_wpis_w_polroczu_h))
    return pd.concat(rows,ignore_index=True)


def coverage_exhibits(root, errors, catalog, cohorts, numbers):
    rounds = club_rounds(root)
    labels = origin_leagues(root,cohorts)
    obs = errors.merge(labels,on=['role',*KEY],validate='one_to_one')
    assert len(obs)==len(errors)==len(labels)
    obs['carry_match'] = obs.carried.eq(1) & obs.assignment.eq('domestic_match')
    obs['carry_unknown'] = obs.carried.eq(1) & obs.assignment.eq('unknown')
    counts = obs.groupby(['role','t','league']).agg(n=('tm_id','size'),carried=('carried','sum'),
        carried_domestic_match=('carry_match','sum'),carried_unknown=('carry_unknown','sum'),
        tm_origin=('assignment',lambda a:a.eq('tm').sum()),match_origin=('assignment',lambda a:a.eq('domestic_match').sum())).reset_index()
    for n in (5,10):
        rounds[['clubs_'+str(n),'players_'+str(n)]] = rounds[['clubs_'+str(n),'players_'+str(n)]].fillna(0).astype(int)
    samples = {'all':set(obs.league)}
    for tag, minimum, share in [('every_club',5,1),('four_fifths',5,.8),('ten_players',10,1)]:
        covered = rounds['clubs_'+str(minimum)].ge(share*rounds.roster_clubs)
        samples[tag] = set(rounds.loc[covered].groupby('league').t.nunique().loc[lambda x:x.eq(len(WINDOWS))].index)
        rounds[tag] = rounds.league.isin(samples[tag])
    assert samples['ten_players'] <= samples['every_club'] <= samples['four_fifths']
    pairs = obs[['role',*KEY,'league','carried','base_error','full_error']].copy()
    for tag,leagues in samples.items():
        pairs[tag] = pairs.league.isin(leagues).astype(int)
    ranking = Path(__file__).resolve().parents[1]/'04_tables_figures.R'
    job = subprocess.run(['Rscript','--vanilla',str(ranking),'--league-sensitivity',str(DRAWS),str(SEED)],
                         input=pairs.to_csv(index=False),text=True,capture_output=True)
    if job.returncode:
        raise ValueError(job.stderr)
    summary = pd.read_csv(io.StringIO(job.stdout))
    original = catalog.loc[~catalog.model.str.startswith('mixture_')].sort_values('val').drop_duplicates(['role','source'])
    old = []
    for role in ROLES:
        test = cohorts[CASE,role]['testowy']
        result = []
        for source in ('tm_fifa','tm_fifa_statsbomb'):
            selected = original.loc[original.role.eq(role) & original.source.eq(source)].iloc[0]
            spec = SimpleNamespace(badanie=CASE,grupa=role,wariant=source,metoda=selected.model,wejscie=selected['mask'])
            pred,_ = forecast(root/NEW,spec,test)
            result.append((selected.model, losses(test,pred)[:,0]))
        (a,x),(b,y) = result
        delta,lo,hi = intervals(test.index.get_level_values('tm_id'),(x-y)[:,None])[0]
        old.append(dict(role=role,base_model=a,full_model=b,n=len(x),base_mae=x.mean(),full_mae=y.mean(),
                        gain_eur=delta,lower_eur=lo,upper_eur=hi,gain_pct=100*delta/x.mean()))
    early = counts.loc[counts.role.eq('pole') & counts.t.eq(WINDOWS[0][0])]
    numbers['RecoveredEarlyLeagues'] = int(early.carried_domestic_match.sum())
    numbers['MissingEarlyLeagues'] = numbers['RecoveredEarlyLeagues']+int(early.carried_unknown.sum())
    numbers['RoundLeagues'] = len(samples['every_club'])
    numbers['OrigCandidates'] = int((~catalog.model.str.startswith('mixture_')).sum())
    numbers['AddedCandidates'] = len(catalog)-numbers['OrigCandidates']
    numbers['AllCandidates'] = len(catalog)
    numbers['WinningMixtures'] = int(catalog.loc[catalog.selected].model.str.startswith('mixture_').sum())
    numbers['OldOutGain'] = f"{old[0]['gain_pct']:.2f}"
    numbers['SalimLast'] = pd.Timestamp(pd.read_csv(root/'Transfermarkt/indeks/wyceny_wedlug_zrodla.csv')
        .loc[lambda d:d.source.str.contains('salimt'),'max_date'].max()).strftime('%d %B %Y')
    second_tiers = ['ES2','IT2','FR2','L2']
    numbers['SecondTierCarry'] = int(counts.loc[counts.league.isin(second_tiers),'carried'].sum())
    numbers['TotalTestCarry'] = int(counts.carried.sum())
    for role,prefix in [('pole','Out'),('bramka','GK')]:
        for sample,tag in [('all','All'),('every_club','Covered'),('four_fifths','Relaxed')]:
            for origin,label in [('pooled',''),(WINDOWS[0][0],'First'),(WINDOWS[1][0],'Second')]:
                r = summary.loc[(summary.role==role)&(summary['sample']==sample)&(summary.origin==origin)].iloc[0]
                key = prefix+tag+label
                for suffix,col in [('N','n'),('Carry','carried')]:
                    numbers[key+suffix]=int(r[col])
                for suffix,col in [('Pct','gain_pct'),('Lo','lower_pct'),('Hi','upper_pct')]:
                    numbers[key+suffix]=f'{r[col]:.2f}'
    return {'league-rounds.csv':rounds.sort_values(['league','t']).to_csv(index=False),
            'league-entries.csv':counts.to_csv(index=False),'league-sensitivity.csv':summary.to_csv(index=False),
            'original-source-comparison.csv':pd.DataFrame(old).to_csv(index=False)}, pairs[['role', *KEY, 'every_club']]
