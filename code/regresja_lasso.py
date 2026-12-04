"""Fit and tune LASSO for feature screening."""

import warnings

import numpy as np
import optuna
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.preprocessing import OneHotEncoder, StandardScaler



class Design:
    """Estimate imputation, factor coding and scales on the training data."""

    def __init__(self, x):
        self.numeric = list(x.select_dtypes('number').dropna(axis=1, how='all'))
        cat = x.select_dtypes(exclude='number')
        self.categorical = list(cat.columns[cat.nunique(dropna=False).gt(1)])
        self.medians = x[self.numeric].median()
        self.indicators = [name for name in self.numeric if x[name].isna().any()]
        self.encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
        self.terms = [(col, 'numeric', '') for col in self.numeric]
        self.terms += [(col, 'missing', '') for col in self.indicators]
        if self.categorical:
            self.encoder.fit(self.categories(x))
            self.terms += [(col, 'category', level) for col, levels in
                           zip(self.categorical, self.encoder.categories_) for level in levels]
        raw = self.raw_matrix(x)
        self.scaler = StandardScaler(with_mean=False).fit(raw)
        self.keep = np.flatnonzero(self.scaler.var_ > 0)
        if not len(self.keep):
            raise ValueError('Wszystkie kolumny w treningu są stałe.')
        self.train = self.scaled(raw)

    def categories(self, x):
        cat = x[self.categorical].astype('string')
        if (cat == '<BRAK>').any().any():
            raise ValueError('Kod braku jest obecny w nazwach kategorii.')
        return cat.fillna('<BRAK>')

    def raw_matrix(self, x):
        num = x[self.numeric].fillna(self.medians).to_numpy(dtype=float)
        ind = x[self.indicators].isna().to_numpy(dtype=float)
        pieces = [sparse.csc_matrix(num), sparse.csc_matrix(ind)]
        if self.categorical:
            pieces.append(self.encoder.transform(self.categories(x)))
        return sparse.hstack(pieces, format='csc')

    def scaled(self, raw):
        return self.scaler.transform(raw).tocsc()[:, self.keep]

    def transform(self, x):
        return self.scaled(self.raw_matrix(x))

    def coefficients(self, model):
        items = []
        for idx, coef in zip(self.keep, model.coef_):
            name, kind, level = self.terms[idx]
            scale = self.scaler.scale_[idx]
            items.append((name, kind, level, scale, coef, coef / scale))
        return pd.DataFrame(items, columns=['cecha', 'typ', 'poziom', 'sd_trening',
                                            'beta_na_sd', 'beta_na_jednostke'])


def max_alpha(x, y):
    """Find the smallest penalty giving an intercept-only fit."""
    value = np.abs(x.T @ (y - y.mean())).max() / len(y)
    if not np.isfinite(value) or value <= 0:
        raise ValueError('Nie można wyznaczyć dodatniej maksymalnej kary LASSO.')
    return value


def fit(x, y, alpha, seed):
    model = Lasso(alpha=alpha, max_iter=3000, tol=1e-5, random_state=seed,
                  selection='cyclic', warm_start=True)
    for limit in (3000, 15000):
        model.set_params(max_iter=limit)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            model.fit(x, y)
        if not any(issubclass(w.category, ConvergenceWarning) for w in caught):
            return model, limit != 3000
    raise RuntimeError(f'Brak zbieżności LASSO dla alpha={alpha:.8g} (15000 iteracji).')


def check_time(train, future):
    if train['h'].max() > min(future.index.get_level_values('t')) or train.index.intersection(future.index).size:
        raise ValueError('Nieprawidłowe daty lub nakładające się klucze w dwóch zbiorach.')


def tune_selector(x, y, xv, yv, n_trials, seed):
    """Select a fraction of the maximum penalty by validation log MAE."""
    design = Design(x)
    xval = design.transform(xv)
    max_penalty = max_alpha(design.train, y)
    fractions = np.geomspace(0.002, 1., n_trials).tolist()
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.GridSampler(
        {'fraction': fractions}, seed=seed))
    best = {}

    def objective(trial):
        fraction = trial.suggest_categorical('fraction', fractions)
        alpha = fraction * max_penalty
        trial.set_user_attr('alpha', alpha)
        try:
            model, repeat = fit(design.train, y, alpha, seed)
        except RuntimeError as err:
            trial.set_user_attr('blad', str(err))
            raise
        trial.set_user_attr('ponowiono_dopasowanie', repeat)
        trial.set_user_attr('iteracje', int(model.n_iter_))
        trial.set_user_attr('luka_dualna', float(model.dual_gap_))
        yhat = model.predict(xval)
        loss = np.abs(yv - yhat).mean()
        if loss < best.get('loss', np.inf):
            best.update(loss=loss, fit=model, yhat=yhat)
        return float(loss)

    study.optimize(objective, n_trials=n_trials, n_jobs=1, catch=(RuntimeError,))
    if not best:
        raise RuntimeError('Nie zakończono zbieżnie żadnej próby.')
    return design, best, study
