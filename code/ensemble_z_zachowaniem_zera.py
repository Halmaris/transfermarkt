"""Choose an ensemble weight while preserving the network’s zero forecasts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import torch

ARTICLE = Path(__file__).resolve().parent
sys.path.insert(0, str(ARTICLE))
from analyse import CASE, KEY, NEW, ROLES, SOURCES, forecast, intervals, losses, read_json, scores
from direction_model import fit
from player_explanations import setup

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
    sys.path.insert(0, str(ARTICLE))
    from modele_drzewa_gam import dopasuj
    from strojenie_optuna import wczytaj_zbior
    torch.set_num_threads(1)
    data = exp / 'dane' / CASE / 'zbiory'
    configs = pd.read_csv(exp / 'porownanie_440/metryki.csv', usecols=[
        'scenariusz', 'proba', 'badanie', 'grupa', 'wariant', 'metoda', 'wejscie', 'mae_log_walidacja'
    ]).query("scenariusz=='uzupelnione' and proba=='wszystkie' and badanie==@CASE and grupa==@role and wariant==@source")
    choices = pd.read_csv(ARTICLE / 'final/recurrent-selection.csv').query('role==@role and source==@source')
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
    test = pd.read_csv(data / role / 'testowy/wynik.csv.gz', float_precision='round_trip').set_index(KEY).sort_index()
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
    benchmark = pd.read_csv(ARTICLE / 'final/recurrent-metrics.csv').query("role==@role and source==@source and branch==@branch and sample=='all'")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(one_cell, [(args.root, role, source) for role in ROLES for source in SOURCES]))
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as temp:
        stage = Path(temp)
        pd.concat([r[1] for r in results],ignore_index=True).to_csv(stage/'prognozy.csv.gz',index=False)
        pd.DataFrame([r[0] for r in results]).to_csv(stage/'wyniki.csv',index=False)
        for file in ('prognozy.csv.gz','wyniki.csv'):
            (stage/file).replace(args.out/file)


if __name__ == '__main__':
    main()
