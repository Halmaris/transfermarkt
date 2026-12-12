"""Score matched predictions, select source-specific winners and analyse transfer fees."""

import json
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from study_files import input_file

# Reconstruct the reported results from frozen forecasts. No model is fitted here.


NEW = 'Eksperyment_tm_kadra365_100'
OLD = 'Eksperyment_tm_pokrycie95_100'
CASE = 'polrocze_urazy'
ROLES = ('pole', 'bramka')
SOURCES = ('tm', 'tm_fifa', 'tm_statsbomb', 'tm_fifa_statsbomb')
METRICS = ['mae_eur', 'rmse_eur', 'mape_proc', 'mae_log']
KEY = ['tm_id', 't']
DRAWS = 2000
SEED = 42


def read_json(path):
    return json.loads(input_file(path).read_text())


def losses(df, forecast):
    base, end = df.tm_eur_t.to_numpy(), df.tm_eur_h.to_numpy()
    assert (base > 0).all() and (end > 0).all() and np.isfinite(forecast).all()
    error = np.abs(base * np.exp(forecast) - end)
    return np.column_stack((error, error**2, 100 * error / end, np.abs(forecast - np.log(end / base))))


def scores(raw):
    result = raw.mean(axis=0)
    result[1] = np.sqrt(result[1])
    return result


def intervals(players, delta):
    """Pointwise percentile intervals for mean paired losses. Resample whole players."""
    ids, group, counts = np.unique(players, return_inverse=True, return_counts=True)
    sums = np.zeros((len(ids), delta.shape[1]))
    np.add.at(sums, group, delta)
    rng = np.random.default_rng(SEED)
    parts = []
    for pos in range(0, DRAWS, 32):
        n = min(32, DRAWS - pos)
        picks = rng.integers(len(ids), size=(n, len(ids)))
        w = np.bincount((picks + np.arange(n)[:, None] * len(ids)).ravel(), minlength=n * len(ids)).reshape(n, -1)
        parts.append(w @ sums / (w @ counts)[:, None])
    return np.column_stack([delta.mean(axis=0), np.quantile(np.vstack(parts), [.025, .975], axis=0).T])


def forecast(experiment, row, target):
    method = row.metoda
    folder = 'porownanie_gru_odslon' if method.endswith('_odslony') else 'porownanie'
    p = experiment / row.badanie / folder / row.grupa / row.wariant / method / row.wejscie
    data = pd.read_csv(p/'prognozy_test.csv.gz', float_precision='round_trip').set_index(KEY, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(data.index, target.index)
    assert data.h.equals(target.h)
    np.testing.assert_array_equal(data[['tm_eur_t', 'tm_eur_h']], target[['tm_eur_t', 'tm_eur_h']])
    np.testing.assert_allclose(data.y, np.log(target.tm_eur_h/target.tm_eur_t), atol=1e-12)
    np.testing.assert_allclose(data.eur_hat, data.tm_eur_t*np.exp(data.y_hat), rtol=3e-7)
    return data.y_hat.to_numpy(dtype=np.float32 if method.startswith('mlp') else np.float64).astype(np.float64), p


def analyse(root, full=False):
    e = root/NEW
    panel = pd.read_csv(e/'dane/panel_cech.csv.gz').set_index(KEY, verify_integrity=True)
    cov = root/'Cechy_dodatkowe'
    wiki = read_json(cov/'wikipedia_odslony_v3/panel/pokrycie.json')
    nt = read_json(cov/'reprezentacja_v2/GOTOWE.json')
    levels = panel.national_team_level.ne('0')
    views = panel.wiki_dni_z_odczytem_28.eq(28) & panel.wiki_dni_z_odczytem_84.eq(84)
    assert levels.sum() == nt['known'] and views.sum() == wiki['po']['pelne_112']
    assert len(panel) == nt['n'] == wiki['po']['obserwacje']
    retro = read_json(cov/'reprezentacja_v2/retrospekcja/wynik.json')['kohorty'][0]
    comp, friendly = panel.tm_kadra_a_o_stawke_365, panel.tm_kadra_a_sparingi_365
    audit = pd.read_csv(root/'Eksperyment_100/audyt_urazow/rejestr_i_wykorzystanie.csv')
    added = audit.loc[audit.comparison.eq('brak odpowiednika w lokalnych kopiach')]
    nums = dict(N=len(panel), People=panel.index.get_level_values('tm_id').nunique(), CompleteWiki=int(views.sum()), BeforeWiki=wiki['przed']['pelne_112'], Known=int(levels.sum()), Recovered=retro['odzyskane'], MissingLevel=int((~levels).sum()), Comp=int(comp.gt(0).sum()), Friendly=int(friendly.gt(0).sum()), BothKinds=int((comp+friendly).gt(0).sum()), Added=len(added), Used=int(added.liczba_obserwacji_z_dowodem.gt(0).sum()), Contract=int(panel.contract_year_gap.notna().sum()), Languages=int(panel.wiki_liczba_jezykow.notna().sum()))
    sel = pd.read_csv(e/'porownanie_440/wybor_walidacyjny.csv')
    all_rows = pd.read_csv(e/'porownanie_440/metryki.csv')
    paired = pd.read_csv(e/'porownanie_440/roznice_sparowane.csv')
    current = sel.query("scenariusz=='uzupelnione' and wybor=='globalny' and proba=='wszystkie'")
    assert not current.duplicated(['badanie','grupa','wariant']).any()
    cohorts, calculated, comparisons, latest, nchecks = {}, {}, {}, {}, 0
    annual_data = {}
    cases = all_rows.badanie.unique()
    for case in cases:
        for role in ROLES:
            directory = e/'dane'/case/'zbiory'/role
            splits = {s:pd.read_csv(input_file(directory/s/'wynik.csv.gz'), float_precision='round_trip').set_index(KEY,verify_integrity=True).sort_index() for s in ('uczacy','walidacyjny','testowy')}
            train, val, test = splits.values()
            assert train.h.max() <= val.index.get_level_values('t').min() and val.h.max() <= test.index.get_level_values('t').min()
            changed = test.tm_eur_t.ne(test.tm_eur_h).to_numpy()
            cohorts[case,role] = splits
            flags = {'wszystkie':np.ones(len(test),dtype=bool), 'zmieniona_kwota':changed}
            configs = all_rows.query('badanie==@case and grupa==@role and proba=="wszystkie"')
            best = current.query('badanie==@case and grupa==@role').set_index('wariant', drop=False)
            diffs = {}
            persist = losses(test, np.zeros(len(test)))
            for sample, keep in flags.items():
                calculated[case,role,'persistence',sample] = scores(persist[keep])
            loss = {}
            for row in configs.itertuples():
                isnew = row.scenariusz == 'uzupelnione'
                selrow = best.loc[row.wariant]
                chosen = isnew and (selrow.metoda,selrow.wejscie)==(row.metoda,row.wejscie)
                if not (chosen or full):
                    continue
                exp = e if isnew else root/OLD
                pred, folder = forecast(exp, row, test)
                raw = losses(test,pred)
                if full:
                    trials = pd.read_csv(folder/'proby_optuna.csv')
                    assert len(trials)==row.proby==100 and trials.state.eq('COMPLETE').all()
                    np.testing.assert_allclose(trials.value.min(),row.mae_log_walidacja,rtol=1e-8)
                for sample, keep in flags.items():
                    archive = all_rows[(all_rows.badanie==case)&(all_rows.grupa==role)&(all_rows.wariant==row.wariant)&(all_rows.metoda==row.metoda)&(all_rows.wejscie==row.wejscie)&(all_rows.scenariusz==row.scenariusz)&(all_rows.proba==sample)]
                    assert len(archive)==1 and archive.n.iloc[0]==keep.sum()
                    value=scores(raw[keep])
                    np.testing.assert_allclose(value,archive[METRICS].iloc[0],rtol=1e-9,atol=1e-10)
                    nchecks+=len(METRICS)
                    if chosen:
                        calculated[case,role,row.wariant,sample]=value
                if chosen:
                    assert np.isclose(row.mae_log_walidacja,configs[(configs.scenariusz==row.scenariusz)&(configs.wariant==row.wariant)].mae_log_walidacja.min(),rtol=1e-12)
                    loss[row.wariant]=raw[:,0]
                    if case in (CASE,'rok_urazy') and row.wariant==SOURCES[-1]:
                        annual_data[case,role]=test.assign(forecast=test.tm_eur_t*np.exp(pred))
                        if case==CASE:
                            latest[role]=annual_data[case,role]
            if case==CASE:
                for short,a,b in [('EA','tm_fifa','tm'),('Events','tm_statsbomb','tm'),('EA | events','tm_fifa_statsbomb','tm_statsbomb'),('Events | EA','tm_fifa_statsbomb','tm_fifa')]:
                    diffs[short]=loss[a]-loss[b]
                comparisons[role]=dict(zip(diffs,intervals(test.index.get_level_values('tm_id'), np.column_stack(list(diffs.values())))))

    fees=fee_cohort(root)
    gain=(fees.tm_eur_t-fees.fee_eur).abs()-(fees.forecast-fees.fee_eur).abs()
    nums.update(Moves=len(fees),FeeWins=int(gain.round(2).gt(0).sum()), FeeGain=gain.mean()/1e6)
    return nums, cohorts, calculated, comparisons, current, paired, fees, nchecks, annual_data


# Date-specific paired MAE contrasts and single-deal influence for the fee comparison.


def by_origin(test, role, baseline_error, model_error, split_entries=False):
    """Compare frozen forecasts on the same rows within each forecast origin."""
    frame = test[['h', 'tm_wpis_w_polroczu_h']].assign(baseline=baseline_error, model=model_error).reset_index()
    assert not frame.duplicated(['tm_id', 't']).any()
    assert np.isfinite(frame[['baseline', 'model']]).all().all()
    rows = []
    for origin, group in frame.groupby('t', sort=True):
        assert group.h.nunique() == 1 and origin < group.h.iloc[0]
        groups = [('all', group)]
        if split_entries:
            flag = group.tm_wpis_w_polroczu_h
            assert flag.isin([0, 1]).all()
            groups.extend([('new_entry', group.loc[flag.eq(1)]), ('carried', group.loc[flag.eq(0)])])
        for status, part in groups:
            assert len(part)
            gain = (part.baseline - part.model).to_numpy()
            estimate, lower, upper = intervals(part.tm_id, gain[:, None])[0]
            rows.append(dict(role=role, origin=origin, endpoint=part.h.iloc[0], status=status, n=len(part),
                             reference_mae_eur=part.baseline.mean(), model_mae_eur=part.model.mean(),
                             gain_eur=estimate, lower_eur=lower, upper_eur=upper))
    return rows


def fee_influence(fees):
    """Delete one transfer at a time, pooled and within each role and origin."""
    keys = ['tm_id', 't', 'transfer_date', 'role']
    deals = fees[keys + ['player', 'tm_eur_t', 'forecast', 'fee_eur']].copy().reset_index(drop=True)
    assert not deals.duplicated(keys).any() and deals.notna().all().all()
    assert np.isfinite(deals[['tm_eur_t', 'forecast', 'fee_eur']]).all().all()
    deals['gain_eur'] = (deals.tm_eur_t - deals.fee_eur).abs() - (deals.forecast - deals.fee_eur).abs()
    summaries = []
    groups = [(('pooled', 'all'), deals), *deals.groupby(['t', 'role'], sort=True)]
    for (origin, role), part in groups:
        gain = part.gain_eur
        n = len(gain)
        assert n > 1
        estimate = gain.mean()
        omitted = (gain.sum() - gain) / (n - 1)
        influence = (omitted - estimate).abs()
        idx = influence.idxmax()
        rounded = gain.round(2)
        non_ties = gain[rounded.ne(0)]
        col = 'after_deletion_pooled_eur' if origin == 'pooled' else 'after_deletion_in_stratum_eur'
        deals.loc[part.index, col] = omitted
        # Use unrounded errors to summarise the non-tied deals in the appendix.
        lower, upper = intervals(part.tm_id, gain.to_numpy()[:, None])[0, 1:]
        summaries.append(dict(origin=origin, role=role, n=n, wins=int(rounded.gt(0).sum()),
                              ties=int(rounded.eq(0).sum()), losses=int(rounded.lt(0).sum()),
                              non_ties=len(non_ties), mean_gain_eur=estimate, lower_eur=lower, upper_eur=upper,
                              median_non_ties_eur=non_ties.median(), omitted_tm_id=int(part.loc[idx, 'tm_id']),
                              omitted_player=part.loc[idx, 'player'], omitted_transfer_date=part.loc[idx, 'transfer_date'],
                              n_equally_influential=int(influence.eq(influence.max()).sum()),
                              after_omission_eur=omitted.loc[idx], min_after_omission_eur=omitted.min(),
                              max_after_omission_eur=omitted.max()))
    assert deals[['after_deletion_pooled_eur', 'after_deletion_in_stratum_eur']].notna().all().all()
    return pd.DataFrame(summaries), deals[keys + ['gain_eur', 'after_deletion_pooled_eur', 'after_deletion_in_stratum_eur']]


def dated_exhibits(root, entries, heads, fees, numbers, row, table):
    """Build one appendix table and machine-readable results in unrounded euros."""
    summary, deletions = fee_influence(fees)
    pooled = summary.loc[summary.origin.eq('pooled')].iloc[0]
    np.testing.assert_allclose(pooled.mean_gain_eur / 1e6, numbers['FeeGain'])
    assert pooled.ties == int(numbers['FeeTies']) and pooled.wins == int(numbers['FeeWins'])
    numbers['FeeMedianAll'] = f'{deletions.gain_eur.median():,.0f}'
    for key, field in [('FeeMedianNonTies', 'median_non_ties_eur'), ('FeeAfterOmission', 'after_omission_eur'),
                       ('FeeMinOmission', 'min_after_omission_eur'), ('FeeMaxOmission', 'max_after_omission_eur')]:
        numbers[key] = f'{pooled[field] / 1e6:.3f}'
    numbers['FeeInfluentialPlayer'] = pooled.omitted_player
    names = {'pole': 'Outfield', 'bramka': 'GK', 'all': 'Both'}
    def origin_label(value):
        return 'Pooled' if value == 'pooled' else pd.Timestamp(value).strftime('%b %Y')
    def amount(value):
        return f'{value / 1000:,.1f}'
    def contrasts(frame):
        lines = []
        for role in ROLES:
            for z in frame.loc[frame.role.eq(role)].itertuples():
                cells = [names[role], origin_label(z.origin)]
                if z.status != 'all':
                    cells.append('New entry' if z.status == 'new_entry' else 'Carried')
                interval = f'{amount(z.gain_eur)} [{amount(z.lower_eur)}, {amount(z.upper_eur)}]'
                pair = (z.reference_mae_eur, z.model_mae_eur)
                mae = [r'\textbf{'+amount(v)+'}' if v < max(pair) else amount(v) for v in pair]
                lines.append(row(*cells, f'{z.n:,}', *mae, interval))
        return lines
    births = (test_player_origins(root)[['tm_id', 'tm_kraj_urodzenia']].dropna()
             .drop_duplicates().set_index('tm_id', verify_integrity=True)['tm_kraj_urodzenia'])
    birth_codes = {'Germany':'DEU', 'France':'FRA', 'Italy':'ITA'}
    fee_rows = []
    for z in pd.concat([summary.loc[summary.role.eq(role)] for role in (*ROLES, 'all')]).itertuples():
        fee_rows.append(row(names[z.role], origin_label(z.origin), f'{z.wins}/{z.ties}/{z.losses}', amount(z.mean_gain_eur),
                            amount(z.median_non_ties_eur), amount(z.after_omission_eur), z.omitted_player + ' (' + birth_codes[births.at[z.omitted_tm_id]] + ')'))
    return {'source-entry-by-origin.csv': entries.to_csv(index=False), 'head-by-origin.csv': heads.to_csv(index=False),
            'fee-influence-by-origin.csv': summary.to_csv(index=False), 'fee-single-deletions.csv': deletions.to_csv(index=False),
            'dated-entries.tex': table('lllrrrr', ['Role','Origin','TM entry','$n$','TM + EA','Full','Gain [95\\% CI]'],
                                       contrasts(entries.loc[entries.status.ne('all')])),
            'dated-heads.tex': table('llrrrr', ['Role','Origin','$n$','Scalar','Mixture','Gain [95\\% CI]'], contrasts(heads)),
            'dated-fees.tex': table('llcrrrl', ['Role','Origin','W/T/L','Mean','Median','After deletion','Deal omitted'], fee_rows)}


# Reconcile disclosed fees and apply the lowest validation loss within each role.


HERE=Path(__file__).resolve().parent

def winners(root):
    original=pd.read_csv(root/NEW/'porownanie_440/metryki.csv')
    original=original.query("badanie==@CASE and proba=='wszystkie' and scenariusz=='uzupelnione'")
    rows=[]
    for role in ROLES:
        for folder in ('Eksperyment_kierunek_100','Eksperyment_kierunek_GRU_100'):
            for f in (root/folder/role).rglob('done.json'):
                if not (f.parent/'forecasts.csv.gz').exists():continue
                meta=read_json(f)
                rows.append(dict(role=role,source=f.relative_to(root/folder/role).parts[0],branch=meta.get('branch','tabular'),mask=meta['regime'],val=meta['val_log_mae'],directory=f.parent))
    best=pd.DataFrame(rows).sort_values('val').drop_duplicates('role').set_index('role')
    assert all(best.loc[r,'val']<original[original.grupa==r].mae_log_walidacja.min() for r in ROLES)
    return best

def fee_cohort(root):
    folder=root/'Eksperyment_100/transfery/rozszerzone_100'
    old=pd.read_csv(folder/'proba_z_datami_ogloszen.csv.gz')
    screen=pd.read_csv(folder/'screening.csv.gz')
    new=screen.merge(pd.read_csv(HERE.parent/'data/additional_fees.csv'),on='name_salimt',validate='many_to_one',suffixes=('','_verified'))
    assert len(new)==6 and new.permanent_paid.all() and not new.loan_at_origin.any()
    assert new.timing.eq('date unverified').all() and (new.announcement>new.t).all() and (new.announcement<=new.h).all()
    assert new.known_agreement_date.isna().all()
    for col in ('fee_source','deal_source'):new[col]=new[col+'_verified']
    new['fee_eur']=new.fixed_eur
    new['player']=new.name_salimt
    new['timing']='announced after origin'
    new['known_agreement_date']=new.announcement
    old_ids=set(pd.read_csv(folder/'przyklady.csv').tm_id)
    old['illustrate']=old.tm_id.isin(old_ids)
    old['fee_origin']=np.where(old.fixed_fee_eur.notna(),'case evidence','TM archive')
    new['fee_origin']='case evidence'
    d=pd.concat([old,new],ignore_index=True)
    assert len(d)==285 and not d.duplicated(['tm_id','transfer_date','from_team_id','to_team_id']).any() and d.illustrate.sum()==10
    assert (d.fee_eur>0).all() and d.tm_pre_eur.notna().all()
    best=winners(root)
    quotes=[]
    for role,z in best.iterrows():
        q=pd.read_csv(z.directory/'forecasts.csv.gz',float_precision='round_trip');q['role']=role
        q['forecast']=q.tm_eur_t*np.exp(q.y_hat)
        quotes.append(q)
    d=d.merge(pd.concat(quotes)[['role',*KEY,'forecast','tm_eur_t','tm_eur_h']],on=['role',*KEY],how='left',validate='many_to_one',suffixes=('','_verified'))
    for col in ('tm_eur_t','tm_eur_h'):
        np.testing.assert_array_equal(d[col],d[col+'_verified'])
    assert d.forecast.notna().all()
    return d

def test_player_origins(root):
    folder = root / NEW / 'dane' / CASE / 'zbiory'
    return pd.concat([pd.read_csv(folder / role / 'testowy/X_tm.csv.gz',
                                  usecols=KEY + ['tm_kraj_urodzenia']) for role in ROLES])


def named(root,d):
    short=d.loc[d.illustrate==1].copy()
    ids=pd.read_csv(root/'Transfermarkt/indeks/identyfikatory_pilkarzy.csv.gz',usecols=['player_id','date_of_birth_salimt','date_of_birth_dcaribou']).rename(columns={'player_id':'tm_id'})
    origins = test_player_origins(root)
    short=short.merge(ids,on='tm_id',validate='one_to_one').merge(origins,on=KEY,validate='one_to_one')
    assert len(short)==10 and short.date_of_birth_salimt.eq(short.date_of_birth_dcaribou).all()
    # Biographical checks for the table only, from the signing announcement (Ivanovic) and RTP (Fernandes).
    short['tm_kraj_urodzenia']=short.tm_kraj_urodzenia.fillna(short.tm_id.map({548028:'Austria',906329:'Guinea-Bissau'}))
    assert short.tm_kraj_urodzenia.notna().all()
    short['age']=[d.year-b.year-((d.month,d.day)<(b.month,b.day)) for d,b in zip(pd.to_datetime(short.transfer_date),pd.to_datetime(short.date_of_birth_salimt))]
    short['surname']=short.player.str.split(' ',n=1).str[1]
    short['short']=short.player.str[0]+'. '+short.surname
    short['sort_key']=short.surname.map(lambda x:unicodedata.normalize('NFKD',x).encode('ascii','ignore').lower())
    return short.sort_values('sort_key')


# Select individual models on validation before scoring the four source bundles.


def candidates(root, *, demo=False):
    from mixtures import TABULAR_STUDY, RECURRENT_STUDY, jobs
    # Only identities, masks and validation losses enter the selection register.
    columns = ['badanie', 'proba', 'scenariusz', 'grupa', 'wariant', 'metoda', 'wejscie', 'mae_log_walidacja']
    original = pd.read_csv(root / NEW / 'porownanie_440/metryki.csv', usecols=columns)
    original = original.query("badanie==@CASE and proba=='wszystkie' and scenariusz=='uzupelnione'")
    rows = [dict(role=r.grupa, source=r.wariant, model=r.metoda, mask=r.wejscie, val=r.mae_log_walidacja)
            for r in original.itertuples()]
    eligible = [(r, s, 'tabular') for r in ROLES for s in SOURCES] + list(jobs())
    for role, source, branch in eligible:
        directory = root / TABULAR_STUDY / role / source if branch == 'tabular' else root / RECURRENT_STUDY / role / source / branch
        meta = read_json(directory/'done.json')
        assert (meta['role'], meta['source'], meta.get('branch', 'tabular')) == (role, source, branch)
        rows.append(dict(role=role, source=source, model='mixture_'+branch, mask=meta['regime'], val=meta['val_log_mae']))
    data = pd.DataFrame(rows)
    assert np.isfinite(data.val).all() and not data.duplicated(['role','source','model','mask']).any()
    assert len(original) == 88 and len(eligible) == 24
    data['selected'] = data.val.eq(data.groupby(['role','source']).val.transform('min'))
    if demo:
        # Small fictional panels can produce exact ties. Prefer the first minimum.
        data['selected'] = data.index.isin(data.groupby(['role','source']).val.idxmin())
    assert data.groupby(['role','source']).selected.sum().eq(1).all()
    return data


def comparison(root, cohorts, value_rows=None, trials=100):
    from mixtures import TABULAR_STUDY, RECURRENT_STUDY
    from network_comparisons import load_fit
    all_models = candidates(root, demo=trials == 2)
    winners = all_models.loc[all_models.selected].set_index(['role','source'])
    rows, comparisons, entry_rows, dated = [], {}, [], []
    for role in ROLES:
        test = cohorts[CASE,role]['testowy']
        validation = cohorts[CASE,role]['walidacyjny']
        errors = {}
        for source in ('persistence', *SOURCES):
            if source == 'persistence':
                model, mask, val = 'persistence', '', np.abs(validation.y).mean()
                pred = np.zeros(len(test))
            else:
                z = winners.loc[role,source]
                model, mask, val = z.model, z['mask'], z.val
                if model.startswith('mixture_'):
                    branch = model.removeprefix('mixture_')
                    directory = root/TABULAR_STUDY/role/source if branch=='tabular' else root/RECURRENT_STUDY/role/source/branch
                    meta, pred_frame = load_fit(directory, test, trials)
                    assert meta['val_log_mae'] == val
                    pred = pred_frame.y_hat.to_numpy()
                else:
                    spec = SimpleNamespace(badanie=CASE, grupa=role, wariant=source, metoda=model, wejscie=mask)
                    pred, _ = forecast(root/NEW, spec, test)
            raw = losses(test, pred)
            errors[source] = raw[:,0]
            rows.append(dict(role=role, source=source, model=model, mask=mask, val=val, n=len(test), **dict(zip(METRICS,scores(raw)))))
        pairs = [('EA','tm_fifa','tm'), ('Events','tm_statsbomb','tm'),
                 ('EA | events','tm_fifa_statsbomb','tm_statsbomb'), ('Events | EA','tm_fifa_statsbomb','tm_fifa')]
        delta = np.column_stack([errors[new]-errors[base] for _,new,base in pairs])
        limits = intervals(test.index.get_level_values('tm_id'), delta)
        comparisons[role] = dict(zip([p[0] for p in pairs],limits))
        # The archived endpoint flag is used only after the forecasts have been scored.
        entry = test.tm_wpis_w_polroczu_h
        assert entry.isin([0,1]).all()
        np.testing.assert_array_equal(test.loc[entry.eq(0),'tm_eur_h'],test.loc[entry.eq(0),'tm_eur_t'])
        gain = errors['tm_fifa']-errors['tm_fifa_statsbomb']
        if value_rows is not None:
            # The price threshold uses only initial quotations from the training split.
            cutoff = cohorts[CASE,role]['uczacy'].tm_eur_t.quantile(.99)
            value_rows.append(pd.DataFrame(dict(role=role, cutoff=cutoff, value=test.tm_eur_t,
                                                base_error=errors['tm_fifa'], full_error=errors['tm_fifa_statsbomb']),
                                           index=test.index).reset_index())
        dated.extend(by_origin(test,role,errors['tm_fifa'],errors['tm_fifa_statsbomb'],split_entries=True))
        for flag,group in [(1,'new_entry'),(0,'carried')]:
            keep=entry.eq(flag).to_numpy()
            value,lo,hi=intervals(test.index.get_level_values('tm_id')[keep],gain[keep,None])[0]
            entry_rows.append(dict(role=role,endpoint=group,n=int(keep.sum()),gain_eur=value,lower_eur=lo,upper_eur=hi,
                                   **{name+'_mae_eur':float(err[keep].mean()) for name,err in errors.items()}))
        np.testing.assert_allclose(np.average([d['gain_eur'] for d in entry_rows[-2:]],
                                              weights=[d['n'] for d in entry_rows[-2:]]),-comparisons[role]['Events | EA'][0])
    return all_models, pd.DataFrame(rows), comparisons, pd.DataFrame(entry_rows), pd.DataFrame(dated)
