"""Select original predictors by role and source using LASSO."""

import argparse
import errno
import filecmp
import tempfile
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from threadpoolctl import threadpool_limits

from regresja_lasso import Design, check_time, fit, max_alpha, tune_selector
from strojenie_optuna import wczytaj_zbior
from zbiory_modeli import ROLES, VARIANTS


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zbiory', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--proby', default=24, type=int)
    parser.add_argument('--seed', default=42, type=int)
    args = parser.parse_args()
    if args.proby < 2:
        parser.error('Wymagane są co najmniej dwie frakcje kary.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    masks, trials = [], []
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=1):
        for role in ROLES:
            for variant in VARIANTS:
                mask, variant_trials = select_variant(args.zbiory, role, variant, args.proby, args.seed)
                masks.append(mask)
                trials.extend(variant_trials)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp)/'selekcja_lasso'
        stage.mkdir()
        pd.concat(masks, ignore_index=True).to_csv(stage/'maska_cech.csv', index=False)
        pd.DataFrame(trials).to_csv(stage/'proby_optuna.csv', index=False)
        try:
            stage.replace(args.out)
        except OSError as err:
            if err.errno not in (errno.ENOTEMPTY, errno.EEXIST) or not args.out.is_dir():
                raise
            expected = {p.name for p in stage.iterdir()}
            existing = {p.name for p in args.out.iterdir()}
            if existing != expected or not all(
                (args.out/name).is_file() and filecmp.cmp(stage/name, args.out/name, shallow=False)
                for name in expected
            ):
                raise ValueError('Istniejące wyniki różnią się od przeliczenia. Wskaż nowy --out.') from err
            print(f'Potwierdzono identyczne maski i próby Optuny w {args.out}.')


if __name__ == '__main__':
    main()
