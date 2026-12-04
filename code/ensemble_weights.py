"""Fit four simplex weights on validation and compare against the original gated ensemble."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from analyse import KEY, ROLES, SOURCES, intervals, losses, scores

MODELS = ['sieć', 'gam', 'catboost', 'rf']
WEIGHTS = ['waga_sieci', 'waga_gam', 'waga_catboost', 'waga_rf']
METRICS = ['mae_eur', 'rmse_eur', 'mape_proc']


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
            np.testing.assert_allclose(a, old.loc[key, [m+'_ensemble' for m in METRICS]].to_numpy(dtype=float), rtol=1e-10)
            for m, old_value, new_value in zip(METRICS, a, b):
                record[m+'_obecny'] = old_value
                record[m+'_cztery_wagi'] = new_value
                record['delta_'+m] = new_value - old_value
            delta, low, high = intervals(frame.tm_id, (after[:, 0] - before[:, 0])[:, None])[0]
            np.testing.assert_allclose(delta, record['delta_mae_eur'], atol=1e-7)
            record.update(dol_95_delta_mae_eur=low, gora_95_delta_mae_eur=high)
        rows.append(record)
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', required=True, type=Path)
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    results, predictions = compare(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out/'wyniki.csv', index=False)
    predictions.to_csv(args.out/'prognozy.csv.gz', index=False)
