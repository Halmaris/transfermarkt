"""Read model inputs and fit the two LASSO masks on their respective training populations."""

import errno
import filecmp
import tempfile
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from panel import ROLES, VARIANTS
from study_files import input_file


# Load model inputs and tune on the chronological validation split.


KEYS = ['tm_id', 't']


def zastosuj_maske(x, folder_selekcji, grupa, wariant, etap):
    """Apply the mask estimated for the appropriate training stage."""
    if etap not in ('strojenie', 'koncowy'):
        raise ValueError('Wybierz etap strojenie lub koncowy.')
    mask = pd.read_csv(Path(folder_selekcji)/'maska_cech.csv')
    part = mask.loc[mask['grupa'].eq(grupa) & mask['wariant'].eq(wariant) & mask['etap'].eq(etap)]
    if part.empty or list(part['cecha']) != list(x.columns) or not part['wybrana'].isin([0, 1]).all():
        raise ValueError(f'Maska nie odpowiada kolumnom: {grupa}/{wariant}/{etap}')
    return x.loc[:, part.loc[part['wybrana'].eq(1), 'cecha'].tolist()]


def wczytaj_zbior(folder, grupa, wariant, zbior, sekwencje=False, *, folder_selekcji=None, etap=None):
    """Align predictors, outcomes and optional sequences by player and date."""
    root = Path(folder)
    directory = root/grupa/zbior
    dtypes = pd.read_csv(input_file(root/'slownik_cech.csv'))
    cats = dtypes.loc[dtypes['type'].eq('category') & dtypes['table'].ne('sekwencja_statsbomb'), 'field']
    # Keep literal league and country codes. Empty fields are missing.
    opts = {'keep_default_na': False, 'na_values': ['']}
    x = pd.read_csv(input_file(directory/f'X_{wariant}.csv.gz'), dtype=dict.fromkeys(cats, 'string'), **opts).set_index(KEYS, verify_integrity=True)
    for field in x.columns.difference(cats):
        x[field] = pd.to_numeric(x[field], errors='raise').astype('float64')
    target = pd.read_csv(input_file(directory/'wynik.csv.gz'), **opts).set_index(KEYS, verify_integrity=True)
    if not x.index.equals(target.index):
        raise ValueError('Różna kolejność obserwacji w danych i w wyniku.')
    if folder_selekcji is not None:
        x = zastosuj_maske(x, folder_selekcji, grupa, wariant, etap)
    elif etap is not None:
        raise ValueError('Podano etap bez katalogu masek.')
    seq = None
    if sekwencje:
        if 'statsbomb' not in wariant:
            raise ValueError('Ten wariant nie obejmuje meczów StatsBomb.')
        seq = pd.read_csv(input_file(directory/'mecze_statsbomb.csv.gz'), **opts).set_index(KEYS)
    return x, target, seq


# Fit and tune LASSO for feature screening.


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


# Select original predictors by role and source using LASSO.


def feature_mask(columns, design, model, role, variant, stage):
    """Retain a predictor if any associated term has a nonzero coefficient."""
    coef = design.coefficients(model)
    active = coef.loc[coef['beta_na_sd'].ne(0)].groupby('cecha').size()
    df = pd.DataFrame({'cecha': columns})
    df['aktywne_skladowe'] = df['cecha'].map(active).fillna(0).astype(int)
    df['wybrana'] = df['aktywne_skladowe'].gt(0).astype(int)
    return df.assign(grupa=role, wariant=variant, etap=stage)[
        ['grupa', 'wariant', 'etap', 'cecha', 'wybrana', 'aktywne_skladowe']]


def select_variant(folder, role, variant, n_trials, seed):
    x, train, _ = wczytaj_zbior(folder, role, variant, 'uczacy')
    xv, val, _ = wczytaj_zbior(folder, role, variant, 'walidacyjny')
    if not x.columns.equals(xv.columns):
        raise ValueError('Różne kolumny w treningu i walidacji.')
    for target in (train, val):
        if (target.empty or not np.isfinite(target[['y', 'tm_eur_t', 'tm_eur_h']]).all().all()
                or target[['tm_eur_t', 'tm_eur_h']].le(0).any().any()):
            raise ValueError('Selekcja wymaga obserwacji ze skończonym celem i dodatnimi wycenami.')
        if not np.allclose(target['y'], np.log(target['tm_eur_h'] / target['tm_eur_t']),
                           rtol=1e-12, atol=1e-12):
            raise ValueError('Niespójna logarytmiczna zmiana wyceny.')
    check_time(train, val)

    design, best, study = tune_selector(x, train.y.to_numpy(), xv, val.y.to_numpy(), n_trials, seed)
    tuning = feature_mask(x.columns, design, best['fit'], role, variant, 'strojenie')
    fraction = study.best_params['fraction']

    # Refit the scales and maximum penalty while keeping the selected fraction.
    pooled = Design(pd.concat([x, xv], verify_integrity=True))
    y = pd.concat([train.y, val.y], verify_integrity=True).to_numpy()
    final_model, _ = fit(pooled.train, y, fraction * max_alpha(pooled.train, y), seed)
    final = feature_mask(x.columns, pooled, final_model, role, variant, 'koncowy')
    trials = [dict(grupa=role, wariant=variant, proba=t.number, stan=t.state.name,
                   wybrana=int(t.number == study.best_trial.number), frakcja_alpha=t.params['fraction'],
                   mae_log_walidacja=t.value, **t.user_attrs) for t in study.trials]
    print(f"{role}/{variant}: {tuning['wybrana'].sum()} -> {final['wybrana'].sum()} z {len(x.columns)}",
          flush=True)
    return pd.concat([tuning, final]), trials


def select_masks(inputs, out, n_trials=100, seed=42):
    out.parent.mkdir(parents=True, exist_ok=True)
    masks, trials = [], []
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=1):
        for role in ROLES:
            for variant in VARIANTS:
                mask, variant_trials = select_variant(inputs, role, variant, n_trials, seed)
                masks.append(mask)
                trials.extend(variant_trials)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'selekcja_lasso'
        stage.mkdir()
        pd.concat(masks, ignore_index=True).to_csv(stage/'maska_cech.csv', index=False)
        pd.DataFrame(trials).to_csv(stage/'proby_optuna.csv', index=False)
        try:
            stage.replace(out)
        except OSError as err:
            if err.errno not in (errno.ENOTEMPTY, errno.EEXIST) or not out.is_dir():
                raise
            expected = {p.name for p in stage.iterdir()}
            existing = {p.name for p in out.iterdir()}
            if existing != expected or not all(
                (out/name).is_file() and filecmp.cmp(stage/name, out/name, shallow=False)
                for name in expected
            ):
                raise ValueError('Istniejące wyniki różnią się od przeliczenia. Wskaż nowy --out.') from err
            print(f'Potwierdzono identyczne maski i próby Optuny w {out}.')
