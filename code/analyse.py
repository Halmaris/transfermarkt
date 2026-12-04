"""Reconstruct the reported results from frozen forecasts. No model is fitted here."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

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
    return json.loads(path.read_text())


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
            splits = {s:pd.read_csv(directory/s/'wynik.csv.gz', float_precision='round_trip').set_index(KEY,verify_integrity=True).sort_index() for s in ('uczacy','walidacyjny','testowy')}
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
    from transfers_revision import fee_cohort
    fees=fee_cohort(root)
    gain=(fees.tm_eur_t-fees.fee_eur).abs()-(fees.forecast-fees.fee_eur).abs()
    nums.update(Moves=len(fees),FeeWins=int(gain.round(2).gt(0).sum()), FeeGain=gain.mean()/1e6)
    return nums, cohorts, calculated, comparisons, current, paired, fees, nchecks, annual_data
