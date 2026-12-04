"""Fit GAM, CatBoost and random forest models for log valuation changes."""

import os

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, SplineTransformer
from threadpoolctl import threadpool_limits


def zaproponuj(metoda, trial):
    """Use the same tuning ranges across roles and source sets."""
    if metoda == 'gam':
        return dict(knots=trial.suggest_int('knots', 3, 6),
                    smooth=trial.suggest_float('smooth', 0.1, 1000.0, log=True),
                    ridge=trial.suggest_float('ridge', 0.1, 100.0, log=True))
    if metoda == 'catboost':
        return dict(iterations=trial.suggest_int('iterations', 200, 700, step=100),
                    depth=trial.suggest_int('depth', 4, 7),
                    learning_rate=trial.suggest_float('learning_rate', 0.025, 0.15, log=True),
                    l2_leaf_reg=trial.suggest_float('l2_leaf_reg', 1.0, 30.0, log=True))
    if metoda == 'rf':
        return dict(n_estimators=trial.suggest_int('n_estimators', 100, 240, step=20),
                    min_samples_leaf=trial.suggest_int('min_samples_leaf', 3, 32, log=True),
                    feature_scale=trial.suggest_float('feature_scale', 0.5, 2.0, log=True),
                    max_samples=trial.suggest_float('max_samples', 0.60, 0.95))
    raise ValueError(f'Nieznana metoda: {metoda}')


def _categories(df, cols):
    """Distinguish missing levels from observed labels."""
    return ('=' + df[cols].astype('string')).fillna('?')


def _numeric(x, xe, cols):
    """Impute training medians and add missingness indicators."""
    train = x[cols].to_numpy(dtype=float, copy=True)
    valid = xe[cols].to_numpy(dtype=float, copy=True)
    mt, mv = np.isnan(train), np.isnan(valid)
    observed = ~mt.all(axis=0)
    train, valid, mt, mv = train[:, observed], valid[:, observed], mt[:, observed], mv[:, observed]
    median = np.nanmedian(train, axis=0)
    train = np.where(mt, median, train)
    valid = np.where(mv, median, valid)
    has_missing = mt.any(axis=0)
    return train, valid, mt[:, has_missing], mv[:, has_missing]


def _basis(a, b, k):
    """Use training quantiles for cubic splines and constant extrapolation."""
    u = np.unique(a)
    if len(u) == 1:
        return None
    if len(u) <= 3:
        # Use a linear term for up to three distinct training levels.
        mean, sd = np.mean(a), np.std(a)
        return ((a - mean) / sd)[:, None], ((b - mean) / sd)[:, None]
    knots = np.unique(np.quantile(a, np.linspace(0, 1, k)))
    transform = SplineTransformer(knots=knots[:, None], degree=3, extrapolation='constant',
                                  include_bias=True)
    return transform.fit_transform(a[:, None]), transform.transform(b[:, None])


def _gam(x, xe, y, nums, cats, params):
    """Fit penalized splines with second-difference and ridge penalties."""
    train, valid, missing, missing_eval = _numeric(x, xe, nums)
    blocks = [np.ones((len(x), 1)), missing]
    eval_blocks = [np.ones((len(xe), 1)), missing_eval]
    penalty_blocks = []
    offset = 1 + missing.shape[1]
    for a, b in zip(train.T, valid.T):
        pair = _basis(a, b, params['knots'])
        if pair is None:
            continue
        basis, basis_eval = pair
        blocks.append(basis)
        eval_blocks.append(basis_eval)
        p = basis.shape[1]
        if p > 2:
            diff = np.diff(np.eye(p), n=2, axis=0)
            penalty_blocks.append((slice(offset, offset + p), diff.T @ diff))
        offset += p
    z = np.column_stack(blocks)
    ze = np.column_stack(eval_blocks)
    gram, rhs = z.T @ z, z.T @ y
    if cats:
        # Keep rare categories as separate ridge-penalized effects.
        enc = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
        cat = enc.fit_transform(_categories(x, cats))
        cat_eval = enc.transform(_categories(xe, cats))
        cross = cat.T @ z
        gram = np.block([[gram, cross.T], [cross, (cat.T @ cat).toarray()]])
        rhs = np.r_[rhs, cat.T @ y]
    # Leave the intercept unpenalized.
    diag = np.arange(1, len(rhs))
    gram[diag, diag] += params['ridge']
    for idx, penalty in penalty_blocks:
        gram[idx, idx] += params['smooth'] * penalty
    coef = linalg.solve(gram, rhs, assume_a='pos')
    prediction = ze @ coef[:z.shape[1]]
    if cats:
        prediction += cat_eval @ coef[z.shape[1]:]
    return prediction


def _forest(x, xe, y, nums, cats, params, seed, threads):
    train, valid, missing, missing_eval = _numeric(x, xe, nums)
    blocks, eval_blocks = [train, missing], [valid, missing_eval]
    if cats:
        enc = OneHotEncoder(max_categories=64, min_frequency=5, handle_unknown='infrequent_if_exist',
                            sparse_output=False, dtype=np.float32)
        blocks.append(enc.fit_transform(_categories(x, cats)))
        eval_blocks.append(enc.transform(_categories(xe, cats)))
    z = np.column_stack(blocks).astype(np.float32)
    ze = np.column_stack(eval_blocks).astype(np.float32)
    mtry = min(z.shape[1], max(1, round(params['feature_scale'] * np.sqrt(z.shape[1]))))
    forest = RandomForestRegressor(n_estimators=params['n_estimators'], min_samples_leaf=params['min_samples_leaf'],
                                   max_samples=params['max_samples'], max_features=mtry, bootstrap=True,
                                   n_jobs=threads, random_state=seed)
    return forest.fit(z, y).predict(ze)


def _catboost(x, xe, y, nums, cats, params, seed, threads):
    from catboost import CatBoostRegressor

    def frame(df):
        result = df[nums].astype('float32')
        if cats:
            result = pd.concat([result, _categories(df, cats).astype('object')], axis=1)
        return result

    model = CatBoostRegressor(**params, loss_function='RMSE', cat_features=cats, random_seed=seed,
                              task_type='CPU', thread_count=threads, allow_writing_files=False, verbose=False)
    model.fit(frame(x), y)
    return model.predict(frame(xe), thread_count=threads)


def dopasuj(metoda, parametry, x, y, x_eval, *, seed, mecze=None, mecze_eval=None):
    """Fit on the training rows and preserve the evaluation order."""
    if metoda not in ('gam', 'catboost', 'rf'):
        raise ValueError(f'Nieznana metoda: {metoda}')
    if not x.columns.is_unique or not x.columns.equals(x_eval.columns):
        raise ValueError('Niezgodne lub powtórzone kolumny zbiorów modelu.')
    if isinstance(y, pd.Series) and not x.index.equals(y.index):
        raise ValueError('Indeksy predyktorów oraz wyniku nie odpowiadają sobie.')
    y = np.asarray(y, dtype=float)
    if not len(x) or y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError('Nieprawidłowa długość lub wartości wyniku treningowego.')
    if not len(x_eval):
        return np.array([], dtype=float)
    usable = x.nunique(dropna=False).gt(1)
    cols = x.columns[usable]
    if not len(cols) or np.ptp(y) == 0:
        return np.full(len(x_eval), y.mean())
    nums = list(x[cols].select_dtypes(include='number').columns)
    cats = [col for col in cols if col not in nums]
    if any(np.isinf(df[nums].to_numpy(dtype=float)).any() for df in (x, x_eval)):
        raise ValueError('Nieskończona wartość predyktora liczbowego.')
    threads = max(1, int(os.environ.get('WYCENA_MODEL_THREADS', '3')))
    with threadpool_limits(limits=threads):
        if metoda == 'catboost':
            pred = _catboost(x, x_eval, y, nums, cats, parametry, seed, threads)
        elif metoda == 'rf':
            pred = _forest(x, x_eval, y, nums, cats, parametry, seed, threads)
        else:
            pred = _gam(x, x_eval, y, nums, cats, parametry)
    if not np.isfinite(pred).all():
        raise ValueError(f'Prognoza {metoda} zawiera brak albo wartość nieskończoną.')
    return np.asarray(pred, dtype=float)
