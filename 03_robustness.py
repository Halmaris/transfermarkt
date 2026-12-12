"""Evaluate predictive distributions, repeat selected fits and backtest earlier dates."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'code'))
from mixtures import RECURRENT_STUDY, TABULAR_STUDY, fit
from evaluation import CASE, DRAWS, KEY, METRICS, NEW, ROLES, SEED, SOURCES, candidates, losses, read_json, scores
from interpretation import med, setup
from model_inputs import wczytaj_zbior
from networks import _tabela, dopasuj
from network_comparisons import check_medians

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtri

SEEDS = range(4201, 4211)
SPLITS = ('uczacy', 'walidacyjny', 'testowy')
DATES = ('2022-06-30', '2022-12-31', '2023-06-30', '2023-12-31', '2024-06-30', '2024-12-31')


def selected(root):
    df = candidates(root).query('selected').copy()
    assert len(df) == 8 and df.model.str.startswith('mixture_').all()
    df['branch'] = df.model.str.removeprefix('mixture_')
    return [row for _, row in df.iterrows()]


def location(root, z):
    if z.branch == 'tabular':
        return root / TABULAR_STUDY / z.role / z.source
    return root / RECURRENT_STUDY / z.role / z.source / z.branch


def metrics(test, pred):
    return dict(zip(METRICS, scores(losses(test, pred))))


def inputs(root, z):
    torch.set_num_threads(1)
    path = location(root, z)
    meta = read_json(path / 'done.json')
    assert z['mask'] == meta['regime'] and np.isclose(z.val, meta['val_log_mae'])
    a, b, sizes, y, test, _ = setup(root, z.role, z, True)
    assert test.index.is_unique and y.index.intersection(test.index).empty
    ref = pd.read_csv(path / 'forecasts.csv.gz').set_index(KEY)
    pd.testing.assert_index_equal(ref.index, test.index)
    np.testing.assert_allclose(test.y, ref.y, atol=1e-10)
    branch = None if z.branch == 'tabular' else z.branch
    return meta, a, b, sizes, y, test, ref, branch


def repeat_fit(job):
    # Keep the mask and tuning result fixed. Change only the PyTorch seed.
    root, z, seeds, out = job
    meta, a, b, sizes, y, test, ref, branch = inputs(root, z)
    for seed in seeds:
        pred, *rest = fit(meta['params'], a, b, sizes, y, sequence=branch, seed=seed)
        assert rest[-1] == meta['parameters']
        row = dict(role=z.role, source=z.source, model=z.model, seed=seed, n=len(test), **metrics(test, pred))
        if seed == 42:
            row['max_log_difference'] = np.max(np.abs(pred - ref.y_hat))
            row['archived_mae'] = metrics(test, ref.y_hat.to_numpy())['mae_eur']
        pd.DataFrame([row]).to_csv(out / f'{z.role}-{z.source}-{seed}.csv', index=False)
        print(z.role, z.source, seed, round(row['mae_eur']), flush=True)


def stability(root, out, workers):
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as temp:
        jobs = []
        for z in selected(root):
            blocks = 5 if z.role == 'pole' and z.branch != 'tabular' else 1
            for i in range(blocks):
                seeds = ([42] if i == 0 else []) + list(SEEDS)[i::blocks]
                jobs.append((root, z, seeds, Path(temp)))
        jobs.sort(key=lambda j: (j[1].role != 'pole', j[1].branch == 'tabular', j[2][-1]))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(repeat_fit, jobs))
        df = pd.concat([pd.read_csv(f) for f in sorted(Path(temp).glob('*.csv'))])
    replay = df.loc[df.seed == 42]
    assert len(replay) == 8
    replay.sort_values(['role', 'source']).to_csv(out / 'seed-replay.csv', index=False)
    df = df.loc[df.seed != 42].drop(columns=['max_log_difference', 'archived_mae'])
    assert len(df) == 80 and not df.duplicated(['role', 'source', 'seed']).any()
    assert np.isfinite(df[METRICS]).all().all()
    df.sort_values(['role', 'source', 'seed']).to_csv(out / 'seed-scores.csv', index=False)


def primary_fit(job):
    """Compare two predictions from the same seed-42 fit, changing only test inputs."""
    from copy import deepcopy
    root, z = job
    meta, a, b, sizes, y, test, _, branch = inputs(root, z)
    limited = deepcopy(b)

    # Standardisation preserves ordering. Indicators in these matrices already span 0 and 1.
    def bound(train, future):
        future.clamp_(train.amin(dim=0), train.amax(dim=0))

    if branch is None:
        bound(a[0], limited[0])
    else:
        bound(a.tab[0], limited.tab[0])
        if a.mecze is not None:
            bound(a.mecze[0], limited.mecze[0])
        if a.dni is not None:
            # Clip readership only, retaining the daily observation mask.
            bound(a.dni[0][:, :, 0].flatten(), limited.dni[0][:, :, 0])

    # Use the original inference batch size for both predictions.
    preds = {}
    def evaluate(net, predict):
        assert not net.training
        batches = torch.arange(len(test)).split(1024 if branch is None else 256)
        with torch.inference_mode():
            for name, data in [('refit', b), ('bounded', limited)]:
                preds[name] = med(torch.cat([predict(data, idx) for idx in batches]))

    pred, *rest = fit(meta['params'], a, b, sizes, y, sequence=branch, seed=SEED, fitted_model=evaluate)
    np.testing.assert_array_equal(preds['refit'], pred)
    assert rest[-1] == meta['parameters'] and np.isfinite(preds['bounded']).all()
    rows = []
    errors = test[['tm_eur_t', 'tm_eur_h']].copy()
    for name, p in preds.items():
        err = losses(test, p)[:, 0]
        errors[name] = err
        rows.append(dict(role=z.role, source=z.source, model=z.model, setting=name, seed=SEED,
                         n=len(test), players=test.index.get_level_values('tm_id').nunique(),
                         **metrics(test, p), max_abs_error=err.max(), max_share=err.max()/err.sum()))
    print(z.role, z.source, 'MAE:', *(round(r['mae_eur'], 2) for r in rows), flush=True)
    return rows, errors


def primary_bounds(root, out, workers):
    """Pair TM + EA and all-source errors by player and date. Export aggregate results only."""
    import subprocess
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(primary_fit, [(root, z) for z in selected(root)]))
    stats = pd.DataFrame([row for rows, _ in results for row in rows])
    assert len(stats) == 16 and np.isfinite(stats[METRICS]).all().all()
    errors = {(rows[0]['role'], rows[0]['source']): df for rows, df in results}
    pairs = []
    for role in ROLES:
        base = errors[role, 'tm_fifa']
        for source in SOURCES:
            pd.testing.assert_frame_equal(base.iloc[:, :2], errors[role, source].iloc[:, :2])
        for setting in ['refit', 'bounded']:
            df = pd.DataFrame(dict(base_error=base[setting], full_error=errors[role, 'tm_fifa_statsbomb'][setting]))
            pairs.append(df.reset_index().assign(role=role, setting=setting))
    script = Path(__file__).with_name('04_tables_figures.R')
    result = subprocess.run(['Rscript', '--vanilla', str(script), '--primary-bounds', str(DRAWS), str(SEED)],
                            input=pd.concat(pairs).to_csv(index=False), capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    stats.to_csv(out / 'test-bounds.csv', index=False)
    (out / 'test-contrasts.csv').write_text(result.stdout)


def backtest(job):
    """Validate on the previous two dates, then refit with all matured labels."""
    root, role, source = job
    torch.set_num_threads(1)
    path = root / NEW / 'dane' / CASE / 'zbiory'
    parts = [wczytaj_zbior(path, role, source, s)[:2] for s in SPLITS[:2]]
    x, y = [pd.concat(items, verify_integrity=True) for items in zip(*parts)]
    assert x.index.equals(y.index)
    np.testing.assert_allclose(y.y, np.log(y.tm_eur_h / y.tm_eur_t), atol=1e-10)
    dates = x.index.get_level_values('t')
    assert (dates < y.h.to_numpy()).all()
    # A small common grid avoids using masks or Optuna winners chosen at later dates.
    grid = [dict(width=w, embedding_dim=4, dropout=0.1, lr=0.001, epochs=e)
            for w, e in product((32, 64), (8, 12))]
    rows = []
    for date in DATES:
        v = sorted(set(dates[dates < date]))[-2:]
        train = y.h.le(v[0])
        val = dates.isin(v)
        past = y.h.le(date)
        test = dates == date
        assert (train | val).equals(past) and not (train & val).any() and not (past & test).any()
        assert y.h[val].max() <= date and test.any()
        yt = y.loc[test]
        common = dict(role=role, source=source, origin=date, validation_start=v[0],
                      train_n=int(train.sum()), validation_n=int(val.sum()), n=len(yt),
                      persistence_mae=metrics(yt, np.zeros(len(yt)))['mae_eur'])
        # Repeat the same test predictions with continuous inputs bounded by past extrema.
        numeric = x.loc[past].select_dtypes('number')
        bounded = x.loc[test].copy()
        bounded[numeric.columns] = bounded[numeric.columns].clip(numeric.min(), numeric.max(), axis=1)
        for model in ('scalar', 'mixture'):
            def predict(p, use, future):
                args = x.loc[use], y.y[use], future
                if model == 'scalar':
                    return dopasuj('mlp', p, *args, seed=42)
                a, b, sizes = _tabela(args[0], args[2])
                return fit(p, a, b, sizes, args[1], seed=42)[0]

            errors = [np.abs(predict(p, train, x.loc[val]) - y.y[val].to_numpy()).mean() for p in grid]
            assert np.isfinite(errors).all()
            best = int(np.argmin(errors))
            pred = predict(grid[best], past, x.loc[test])
            limited = predict(grid[best], past, bounded)
            error = losses(yt, pred)[:, 0]
            worst = np.argmax(error)
            rows.append(dict(**common, model=model, **grid[best], val_log_mae=errors[best],
                             **metrics(yt, pred), max_abs_error=error[worst],
                             max_share=error[worst]/error.sum(), bounded_mae=metrics(yt, limited)['mae_eur']))
        print(role, source, date, len(yt), flush=True)
    return rows


def rolling(root, out, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = pool.map(backtest, product([root], ROLES, SOURCES))
        df = pd.DataFrame([row for part in parts for row in part])
    assert len(df) == 96 and np.isfinite(df[METRICS + ['bounded_mae']]).all().all()
    assert df.groupby(['role', 'origin']).n.nunique().eq(1).all()
    df.to_csv(out / 'rolling-scores.csv', index=False)


def quantile(df, q):
    """Invert the two lognormal tails and the jump at zero on the log-change scale."""
    y = np.zeros(len(df))
    for side, tail, sign in [('down', q, -1), ('up', 1 - q, 1)]:
        p = df['p_' + side].to_numpy()
        mask = p > tail
        z = -ndtri(tail / p[mask])
        y[mask] = sign * np.exp(df['mu_' + side].to_numpy()[mask] + z * df['sigma_' + side].to_numpy()[mask])
    return y


def entry_probability(parts):
    """Forecast a new TM entry using information known at the origin only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    def features(x):
        df = x[['tm_dni_od_wyceny', 'tm_wyceny_365', 'tm_liga']].copy()
        df['tm_liga'] = df.tm_liga.fillna('<unknown>')
        df['half'] = df.index.get_level_values('t').str[5:7]
        df['value'] = np.log(x.tm_wycena_eur)
        return df
    train, valid, test = parts
    x = features(pd.concat([train[0], valid[0]]))
    y = pd.concat([train[1], valid[1]])
    assert x.index.equals(y.index) and y.h.max() <= test[0].index.get_level_values('t').min()
    num = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    prep = ColumnTransformer([('n', num, ['tm_dni_od_wyceny', 'tm_wyceny_365', 'value']),
                              ('c', OneHotEncoder(handle_unknown='ignore'), ['tm_liga', 'half'])])
    model = make_pipeline(prep, LogisticRegression(max_iter=2000, C=1.0, tol=1e-8))
    model.fit(x, y.tm_wpis_w_polroczu_h)
    assert model[-1].n_iter_.max() < 2000
    return model.predict_proba(features(test[0]))[:, 1], y.tm_wpis_w_polroczu_h.mean()


def crossing(ids, gain, fresh):
    """Hold stratum means fixed. Count bootstrap samples with no interior crossing."""
    _, group = np.unique(ids, return_inverse=True)
    n = group.max() + 1
    data = np.zeros((n, 4))
    np.add.at(data, group, np.column_stack((gain * fresh, fresh, gain * ~fresh, ~fresh)))
    def threshold(t):
        a, b = t[..., 0] / t[..., 1], t[..., 2] / t[..., 3]
        return np.where(a * b < 0, a / (a - b), np.nan)
    rng = np.random.default_rng(42)
    draws = np.concatenate([threshold(data[rng.integers(n, size=(20, n))].sum(axis=1)) for _ in range(100)])
    return dict(carry_threshold=threshold(data.sum(axis=0)).item(), valid_crossings=np.isfinite(draws).sum(),
                lo=np.nanquantile(draws, .025), hi=np.nanquantile(draws, .975))


def diagnostics(root):
    """Read the eight validation winners and verify the complete paired cohorts."""
    report, calibration, updates, conditional = [], [], [], []
    winners = selected(root)
    for role in ROLES:
        folder = root / NEW / 'dane' / CASE / 'zbiory'
        parts = [wczytaj_zbior(folder, role, 'tm', s)[:2] for s in SPLITS]
        past = pd.concat([parts[0][1], parts[1][1]], verify_integrity=True)
        test = parts[2][1]
        assert test.index.is_unique and set(test.tm_wpis_w_polroczu_h) == {0, 1}
        assert (test.tm_eur_t > 0).all() and (test.tm_eur_h > 0).all()
        np.testing.assert_allclose(test.y, np.log(test.tm_eur_h / test.tm_eur_t), atol=1e-10)
        prior = np.bincount(np.sign(past.y).astype(int) + 1, minlength=3) / len(past)
        truth = np.eye(3)[np.sign(test.y).astype(int) + 1]
        ref = np.square(truth - prior).sum(axis=1).mean()
        errors = {}
        for z in [z for z in winners if z.role == role]:
            path = location(root, z) / 'forecasts.csv.gz'
            df = pd.read_csv(path, float_precision='round_trip').set_index(KEY)
            assert df.index.is_unique
            pd.testing.assert_index_equal(test.index, df.index)
            assert test.h.equals(df.h)
            np.testing.assert_allclose(test[['tm_eur_t','tm_eur_h','y']], df[['tm_eur_t','tm_eur_h','y']], atol=1e-10)
            check_medians(df)
            np.testing.assert_allclose(quantile(df, .5), df.y_hat, atol=1e-10)
            errors[z.source] = losses(test, df.y_hat.to_numpy())[:, 0]
            p = df[['p_down', 'p_zero', 'p_up']].to_numpy()
            bs = np.square(p - truth).sum(axis=1).mean()
            row = dict(role=role, source=z.source, model=z.model, n=len(df), brier=bs, prior_brier=ref,
                       skill=1 - bs / ref, mae_eur=errors[z.source].mean())
            for j, name in enumerate(('down', 'same', 'up')):
                for k, ix in enumerate(np.array_split(np.argsort(p[:, j], kind='stable'), 10)):
                    calibration.append(dict(role=role, source=z.source, direction=name, bin=k + 1,
                                            n=len(ix), predicted=p[ix, j].mean(), observed=truth[ix, j].mean()))
            previous = np.zeros(len(df), dtype=bool)
            for level in (50, 80, 95):
                alpha = (100 - level) / 200
                low, high = quantile(df, alpha), quantile(df, 1 - alpha)
                assert np.all((low <= df.y_hat + 1e-10) & (high >= df.y_hat - 1e-10))
                inside = (low <= df.y.to_numpy()) & (df.y.to_numpy() <= high)
                assert (inside | ~previous).all()
                previous = inside
                # A closed interval includes the entire probability jump at either zero boundary.
                excluded_low = np.where(low == 0, p[:, 0], alpha)
                excluded_high = np.where(high == 0, p[:, 2], alpha)
                row[f'coverage{level}'] = inside.mean()
                row[f'mass{level}'] = (1 - excluded_low - excluded_high).mean()
                row[f'width{level}'] = (high - low).mean()
                assert row[f'mass{level}'] >= level / 100 - 1e-10
            report.append(row)

        fresh = test.tm_wpis_w_polroczu_h.to_numpy().astype(bool)
        assert np.all(test.y.to_numpy()[~fresh] == 0)
        gain = errors['tm_fifa'] - errors['tm_fifa_statsbomb']
        prob, rate = entry_probability(parts)
        assert np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1))
        for date in ['pooled', *sorted(test.index.get_level_values('t').unique())]:
            use = np.ones(len(test), bool) if date == 'pooled' else test.index.get_level_values('t') == date
            ids = test.index.get_level_values('tm_id').to_numpy()[use]
            e, g = fresh[use], gain[use]
            item = dict(role=role, origin=date, n=int(use.sum()), carried=int((~e).sum()),
                        fresh_gain=g[e].mean(), carried_gain=g[~e].mean(), gain=g.mean(),
                        predicted_fresh=prob[use].mean(), observed_fresh=e.mean(),
                        entry_brier=np.mean((prob[use] - e)**2), prior_brier=np.mean((rate - e)**2))
            if role == 'pole':
                item.update(crossing(ids, g, e))
            updates.append(item)
        for k, ix in enumerate(np.array_split(np.argsort(prob, kind='stable'), 5)):
            conditional.append(dict(role=role, quintile=k + 1, n=len(ix), predicted=prob[ix].mean(),
                                    observed=fresh[ix].mean(), gain_eur=gain[ix].mean()))
    return {name:pd.DataFrame(rows) for name, rows in [('probability-scores', report),
            ('calibration', calibration), ('entry-probability', updates), ('entry-quintiles', conditional)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('private/data'))
    parser.add_argument('--out', type=Path, default=Path('results/robustness'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--stage', choices=['all', 'bounds', 'seeds', 'rolling', 'probabilities'], default='all')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage in ('probabilities', 'all'):
        for name, df in diagnostics(args.root.resolve()).items():
            df.to_csv(args.out / (name + '.csv'), index=False)
    if args.stage in ('seeds', 'all'):
        stability(args.root.resolve(), args.out, args.workers)
    if args.stage in ('bounds', 'all'):
        primary_bounds(args.root.resolve(), args.out, args.workers)
    if args.stage in ('rolling', 'all'):
        rolling(args.root.resolve(), args.out, args.workers)


if __name__ == '__main__':
    main()
