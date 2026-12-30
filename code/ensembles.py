"""Estimate zero-preserving ensemble weights on validation and score the test predictions."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linprog, minimize_scalar

from evaluation import CASE, KEY, NEW, ROLES, SOURCES, forecast, intervals, losses, read_json, scores
from interpretation import setup
from study_files import input_file

from mixtures import fit

# Choose an ensemble weight while preserving the network’s zero forecasts.


CLASSICAL = ('gam', 'catboost', 'rf')


def mix(neural, classical, weight):
    """Combine changes only for nonzero neural forecasts."""
    return np.where(neural == 0., 0., weight * neural + (1. - weight) * classical)


def choose_weight(target, neural, classical):
    """Minimize MAE using the weighted median of loss breakpoints."""
    slope = neural - classical
    take = (neural != 0.) & (slope != 0.)
    if not take.any():
        return 1.
    knots = (target[take] - classical[take]) / slope[take]
    weights = np.abs(slope[take])
    order = np.argsort(knots, kind='stable')
    cumulative = weights[order].cumsum()
    # For a flat optimum, prefer the largest neural weight.
    i = np.searchsorted(cumulative, cumulative[-1] / 2., side='right')
    weight = float(np.clip(knots[order[i]], 0., 1.))
    def error(w):
        return np.mean(np.abs(target - mix(neural, classical, w)))
    numeric = minimize_scalar(error, bounds=(0., 1.), method='bounded', options={'xatol': 1e-12})
    assert numeric.success and error(weight) <= min(numeric.fun, error(0.), error(1.)) + 1e-12
    return weight


def check_target(current, expected):
    pd.testing.assert_index_equal(current.index, expected.index)
    assert current.index.is_unique and current.h.equals(expected.h)
    np.testing.assert_array_equal(current[['tm_eur_t', 'tm_eur_h']], expected[['tm_eur_t', 'tm_eur_h']])
    np.testing.assert_allclose(current.y, np.log(expected.tm_eur_h / expected.tm_eur_t), atol=1e-12, rtol=0)


def one_cell(args):
    root, role, source = args
    exp = root / NEW
    from tabular_models import dopasuj
    from model_inputs import wczytaj_zbior
    torch.set_num_threads(1)
    data = exp / 'dane' / CASE / 'zbiory'
    configs = pd.read_csv(exp / 'porownanie_440/metryki.csv', usecols=[
        'scenariusz', 'proba', 'badanie', 'grupa', 'wariant', 'metoda', 'wejscie', 'mae_log_walidacja'
    ]).query("scenariusz=='uzupelnione' and proba=='wszystkie' and badanie==@CASE and grupa==@role and wariant==@source")
    choices = pd.read_csv(root / 'Eksperyment_kierunek_GRU_100/porownanie/selection.csv').query('role==@role and source==@source')
    assert len(choices) == 1
    chosen = choices.iloc[0]
    branch = chosen.branch
    net_dir = root / 'Eksperyment_kierunek_100' / role / source if branch == 'tabular' else root / 'Eksperyment_kierunek_GRU_100' / role / source / branch
    net_meta = read_json(net_dir / 'done.json')
    assert (net_meta['role'], net_meta['source'], net_meta.get('branch', 'tabular')) == (role, source, branch)
    spec = pd.Series(dict(source=source, branch=branch, mask=net_meta['regime']))
    a, b, sizes, y, validation, _ = setup(root, role, spec, False)
    assert y.index.is_unique and y.index.intersection(validation.index).empty
    assert y.index.get_level_values('t').max() < validation.index.get_level_values('t').min()
    prediction, *_ = fit(net_meta['params'], a, b, sizes, y, sequence=None if branch == 'tabular' else branch)
    val = validation[['h','tm_eur_t','tm_eur_h','y']].copy()
    val['sieć'] = prediction
    assert np.isfinite(prediction).all()
    np.testing.assert_allclose(np.abs(val.y - prediction).mean(), [chosen.validation_log_mae, net_meta['val_log_mae']], atol=1e-8, rtol=0)
    del a, b

    models = {}
    for method in CLASSICAL:
        rows = configs.loc[configs.metoda.eq(method)].copy()
        assert set(rows.wejscie) == {'lasso','pelne'} and len(rows) == 2
        row = rows.assign(masked=rows.wejscie.eq('lasso')).sort_values(['mae_log_walidacja','masked']).iloc[0].copy()
        model_dir = exp / CASE / 'porownanie' / role / source / method / row.wejscie
        params = read_json(model_dir / 'parametry.json')
        seed = read_json(model_dir / 'gotowe.json')['seed']
        mask = exp / CASE / 'selekcja_lasso' if row.wejscie == 'lasso' else None
        opts = dict(folder_selekcji=mask, etap='strojenie' if mask else None)
        xt, yt, _ = wczytaj_zbior(data, role, source, 'uczacy', **opts)
        xv, yv, _ = wczytaj_zbior(data, role, source, 'walidacyjny', **opts)
        check_target(yv, val)
        assert yt.h.max() <= val.index.get_level_values('t').min()
        val[method] = dopasuj(method, params['wybrane'], xt, yt.y, xv, seed=seed)
        loss = np.abs(val[method] - val.y).mean()
        np.testing.assert_allclose(loss, [row.mae_log_walidacja, params['mae_log_walidacja']], rtol=0, atol=1e-8)
        models[method] = row
    assert np.isfinite(val[['y','sieć',*CLASSICAL]]).all().all()
    average = val[list(CLASSICAL)].mean(axis=1).to_numpy()
    weight = choose_weight(val.y.to_numpy(), val['sieć'].to_numpy(), average)
    val['ensemble'] = mix(val['sieć'].to_numpy(), average, weight)

    # Read test forecasts only after fixing the validation weight.
    test = pd.read_csv(input_file(data / role / 'testowy/wynik.csv.gz'), float_precision='round_trip').set_index(KEY).sort_index()
    test = test[['h','tm_eur_t','tm_eur_h','y']].copy()
    assert val.h.max() <= test.index.get_level_values('t').min() and val.index.intersection(test.index).empty
    net = pd.read_csv(net_dir / 'forecasts.csv.gz', float_precision='round_trip').set_index(KEY).sort_index()
    check_target(net, test)
    test['sieć'] = net.y_hat
    for method, row in models.items():
        test[method], _ = forecast(exp, row, test)
    test['ensemble'] = mix(test['sieć'].to_numpy(), test[list(CLASSICAL)].mean(axis=1).to_numpy(), weight)
    for frame in (val, test):
        assert np.isfinite(frame[['y', 'sieć', *CLASSICAL, 'ensemble']]).all().all()
        assert frame.loc[frame['sieć'].eq(0.), 'ensemble'].eq(0.).all()
    raw_net = losses(test, test['sieć'].to_numpy())
    raw_mix = losses(test, test.ensemble.to_numpy())
    s_net, s_mix = scores(raw_net), scores(raw_mix)
    benchmark = pd.read_csv(root / 'Eksperyment_kierunek_GRU_100/porownanie/metrics.csv').query("role==@role and source==@source and branch==@branch and sample=='all'")
    assert len(benchmark) == 1 and len(test) == benchmark.n.item()
    np.testing.assert_allclose(s_net, benchmark[['mae_eur','rmse_eur','mape_proc','mae_log']].to_numpy().ravel(), rtol=1e-9)
    delta, low, high = intervals(test.index.get_level_values('tm_id'), (raw_mix[:,0] - raw_net[:,0])[:,None])[0]
    summary = dict(grupa=role, wariant=source, galaz_sieci=branch, waga_sieci=weight, waga_kazdego_pozostalego=(1.-weight)/3,
                   n_walidacja=len(val), n_test=len(test), zera_sieci_test=int(test['sieć'].eq(0).sum()),
                   mae_log_walidacja_siec=np.abs(val.y-val['sieć']).mean(), mae_log_walidacja_ensemble=np.abs(val.y-val.ensemble).mean(),
                   delta_mae_eur=delta, dol_95_delta_mae_eur=low, gora_95_delta_mae_eur=high)
    for label, values in [('siec',s_net),('ensemble',s_mix)]:
        summary.update({metric+'_'+label:value for metric,value in zip(('mae_eur','rmse_eur','mape_proc'), values[:3])})
    summary.update({f'maska_{k}':v.wejscie for k,v in models.items()})
    frames = pd.concat([val.assign(zbior='walidacja'),test.assign(zbior='test')]).assign(grupa=role, wariant=source)
    print(f'{role}/{source}: w={weight:.6f}, delta MAE={delta:.2f} EUR', flush=True)
    return summary, frames.reset_index()


def fit_equal_ensemble(root, out, workers=4):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one_cell, [(root, role, source) for role in ROLES for source in SOURCES]))
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        pd.concat([r[1] for r in results],ignore_index=True).to_csv(stage/'prognozy.csv.gz',index=False)
        pd.DataFrame([r[0] for r in results]).to_csv(stage/'wyniki.csv',index=False)
        for file in ('prognozy.csv.gz','wyniki.csv'):
            (stage/file).replace(out/file)


# Fit four simplex weights on validation and compare against the original gated ensemble.


MODELS = ['sieć', 'gam', 'catboost', 'rf']
WEIGHTS = ['waga_sieci', 'waga_gam', 'waga_catboost', 'waga_rf']
FEE_SCALE_METRICS = ['mae_eur', 'rmse_eur', 'mape_proc']


def predict(frame, weights):
    """Keep the network's zero changes, otherwise average the four log changes."""
    return np.where(frame['sieć'].eq(0), 0., frame[MODELS].to_numpy() @ weights)


def fit_weights(validation):
    # The dual of absolute-error minimisation has just four inequality constraints.
    moving = validation.loc[validation['sieć'].ne(0)]
    if moving.empty:
        return np.full(len(MODELS), .25)
    x, y = moving[MODELS].to_numpy(), moving.y.to_numpy()
    dual = linprog(-np.r_[y, 1.], A_ub=np.column_stack([x.T, np.ones(len(MODELS))]),
                   b_ub=np.zeros(len(MODELS)), bounds=[(-1., 1.)] * len(y) + [(None, None)],
                   method='highs-ds')
    if not dual.success:
        raise ValueError(dual.message)
    weights = -dual.ineqlin.marginals
    assert weights.min() >= -1e-10 and abs(weights.sum() - 1.) < 1e-9
    weights = np.maximum(weights, 0.)
    weights /= weights.sum()
    # Equality of primal loss and dual bound certifies the global optimum.
    np.testing.assert_allclose(np.abs(y - x @ weights).sum(), -dual.fun, rtol=1e-10, atol=1e-7)
    return weights


def compare(root):
    folder = root / 'Ensemble_z_zachowaniem_zera'
    data = pd.read_csv(folder / 'prognozy.csv.gz', float_precision='round_trip')
    old = pd.read_csv(folder / 'wyniki.csv').set_index(['grupa', 'wariant'])
    assert old.index.is_unique
    assert not data.duplicated(['grupa', 'wariant', 'zbior', *KEY]).any()
    assert data.notna().all().all() and np.isfinite(data[[*MODELS, 'y', 'ensemble', 'tm_eur_t', 'tm_eur_h']]).all().all()
    assert (data[['tm_eur_t', 'tm_eur_h']] > 0).all().all()
    np.testing.assert_allclose(data.y, np.log(data.tm_eur_h/data.tm_eur_t), atol=1e-12)
    keys = [(r, s) for r in ROLES for s in SOURCES]
    groups = data.groupby(['grupa', 'wariant', 'zbior'])
    assert set(groups.groups) == {(*k, part) for k in keys for part in ('walidacja', 'test')}
    # Freeze all eight fits before scoring either ensemble on the test data.
    weights = {k: fit_weights(groups.get_group((*k, 'walidacja'))) for k in keys}
    rows, predictions = [], []
    for key in keys:
        role, source = key
        val = groups.get_group((*key, 'walidacja'))
        test = groups.get_group((*key, 'test'))
        assert val.h.max() <= test.t.min()
        for part, frame in [('walidacja', val), ('test', test)]:
            same = groups.get_group((role, 'tm', part))
            assert frame[[*KEY, 'h', 'tm_eur_t', 'tm_eur_h']].reset_index(drop=True).equals(same[[*KEY, 'h', 'tm_eur_t', 'tm_eur_h']].reset_index(drop=True))
            assert len(frame) == old.loc[key, 'n_' + part]
        w = weights[key]
        base_w = old.loc[key, 'waga_sieci']
        record = dict(grupa=role, wariant=source, **dict(zip(WEIGHTS, w)), n_walidacja=len(val), n_test=len(test))
        for part, frame in [('walidacja', val), ('test', test)]:
            previous = predict(frame, [base_w, *([(1. - base_w)/3.] * 3)])
            np.testing.assert_allclose(previous, frame.ensemble, rtol=0, atol=1e-12)
            adjusted = predict(frame, w)
            zero = frame['sieć'].eq(0)
            assert (adjusted[zero] == 0.).all()
            record['zera_sieci_' + part] = int(zero.sum())
            pred = frame[[*KEY, 'h', 'tm_eur_t', 'tm_eur_h', 'grupa', 'wariant', 'zbior']].assign(ensemble_obecny=frame.ensemble, ensemble_cztery_wagi=adjusted)
            predictions.append(pred)
            if part == 'walidacja':
                record['wal_mae_log_obecny'] = np.abs(frame.y - frame.ensemble).mean()
                record['wal_mae_log_cztery_wagi'] = np.abs(frame.y - adjusted).mean()
                assert record['wal_mae_log_cztery_wagi'] <= record['wal_mae_log_obecny'] + 1e-12
                continue
            before, after = losses(frame, frame.ensemble), losses(frame, adjusted)
            a, b = scores(before)[:3], scores(after)[:3]
            np.testing.assert_allclose(a, old.loc[key, [m+'_ensemble' for m in FEE_SCALE_METRICS]].to_numpy(dtype=float), rtol=1e-10)
            for m, old_value, new_value in zip(FEE_SCALE_METRICS, a, b):
                record[m+'_obecny'] = old_value
                record[m+'_cztery_wagi'] = new_value
                record['delta_'+m] = new_value - old_value
            delta, low, high = intervals(frame.tm_id, (after[:, 0] - before[:, 0])[:, None])[0]
            np.testing.assert_allclose(delta, record['delta_mae_eur'], atol=1e-7)
            record.update(dol_95_delta_mae_eur=low, gora_95_delta_mae_eur=high)
        rows.append(record)
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)
