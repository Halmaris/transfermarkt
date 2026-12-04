"""Grouped importance of the validation-selected three-source models in Table 3."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from analyse import NEW, read_json
from direction_model import fit
from direction_sequences import STUDY
from explain import IMPORTANCE_REPEATS, SEED, explanations, family
from player_explanations import med, packed_predictor, setup
from primary_results import candidates

SOURCE = 'tm_fifa_statsbomb'
OUTPUT = 'Interpretacja_trzy_zrodla_tabela3'


def check_sequence_swaps(test, x, yt, predict, baseline, repeats):
    # Replay the first permutation through the raw GRU inputs, including their masks.
    rng = np.random.default_rng(SEED)
    dates = yt.index.get_level_values('t').to_numpy()
    order = np.arange(len(yt))
    for date in np.unique(dates):
        ids = np.flatnonzero(dates == date)
        order[ids] = rng.permutation(ids)
    numeric = x.select_dtypes(include='number')
    missing = numeric.isna().any() & ~numeric.isna().all()
    numeric_names = [*numeric.columns, *numeric.columns[missing]]
    cat_names = [c for c in x if c not in numeric]
    for group in ['Match events', 'Public attention']:
        tab = []
        for values, names in zip(test.tab, (numeric_names, cat_names)):
            mask = np.array([family(name) == group for name in names], dtype=bool)
            assert len(mask) == values.shape[1]
            mixed = values.clone()
            mixed[:,mask] = values[order][:,mask]
            tab.append(mixed)
        shifted = replace(test, tab=tuple(tab))
        if group == 'Match events':
            flat, starts, counts = test.mecze
            shifted.mecze = (flat, starts[order], counts[order])
        else:
            shifted.dni = tuple(values[order] for values in test.dni)
        pred = np.concatenate([med(predict(shifted, idx)) for idx in torch.arange(len(yt)).split(256)])
        delta = np.abs(yt.y.to_numpy()-pred).mean() - baseline
        np.testing.assert_allclose(delta, repeats.loc[group,'delta_log_mae'], atol=2e-8, rtol=0)



def run(root, output, role):
    winner = candidates(root).query('role == @role and source == @SOURCE and selected').iloc[0].copy()
    if winner.model != 'mixture_both':
        raise ValueError(f'Unexpected architecture in Table 3: {winner.model}')
    winner['branch'] = 'both'
    directory = root / STUDY / role / SOURCE / winner.branch
    meta = read_json(directory/'done.json')
    assert meta['regime'] == winner['mask'] and meta['val_log_mae'] == winner.val
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    torch.set_num_threads(1)
    print(f'{role}: refitting trial {meta["trial"]} with {winner["mask"]} tabular inputs', flush=True)
    train, test, sizes, y, yt, x = setup(root, role, winner, True)
    trained = []
    pred, prob, mu, sigma, count = fit(meta['params'], train, test, sizes, y, sequence=winner.branch,
                                       fitted_model=lambda net, predict: trained.append((net, predict)))
    net, predict = trained[0]
    archive = pd.read_csv(directory/'forecasts.csv.gz', float_precision='round_trip').set_index(['tm_id','t'])
    assert archive.index.is_unique and yt.index.equals(archive.index) and count == meta['parameters']
    parameters = ['p_down','p_zero','p_up','mu_down','mu_up','sigma_down','sigma_up','y_hat']
    np.testing.assert_allclose(np.column_stack((prob,mu,sigma,pred)), archive[parameters], atol=1e-9, rtol=1e-9)
    assert np.array_equal(pred == 0, archive.y_hat.to_numpy() == 0)
    np.testing.assert_allclose(yt.y, archive.y, atol=1e-12)
    out = output/role
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        encode, median, labels = packed_predictor(net, predict, x, winner.branch, meta['params']['width'])
        def packed(data, n):
            return torch.cat([encode(data, batch) for batch in torch.arange(n).split(256)])
        def forecast(rows):
            return torch.from_numpy(median(rows))
        pooled = packed(train, len(x))
        observed = packed(test, len(yt))
        assert len(labels) == observed.shape[1] == pooled.shape[1]
        packed_pred = forecast(observed).numpy()
        np.testing.assert_allclose(packed_pred, pred, atol=2e-6, rtol=2e-6)
        assert np.array_equal(packed_pred == 0, pred == 0)
        print(f'{role}: {len(yt)} archived forecasts verified; computing family permutations and SHAP', flush=True)
        explanations(forecast, pooled, observed, yt.y.to_numpy(), yt.index.get_level_values('t').to_numpy(),
                     labels, role, SOURCE, out)
        repeats = pd.read_csv(out/'permutations.csv').query('repeat == 0').set_index('group')
        check_sequence_swaps(test, x, yt, predict, np.abs(yt.y.to_numpy()-pred).mean(), repeats)
    record = dict(permutations=IMPORTANCE_REPEATS,role=role, source=SOURCE, model=winner.model, mask=winner['mask'], trial=meta['trial'],
                  validation_log_mae=winner.val, test_log_mae=np.mean(np.abs(pred-yt.y.to_numpy())),
                  n_test=len(yt), n_pooled=len(x), max_refit_error=float(abs(pred-archive.y_hat.to_numpy()).max()),
                  max_packed_error=float(abs(packed_pred-pred).max()), test_zeros=int((pred==0).sum()))
    (out/'run.json').write_text(json.dumps(record, indent=2)+'\n')
    print(f'{role}: completed', flush=True)


def exhibits(root, primary):
    """Verify family summaries against all permutation repeats, local SHAP and Table 3."""
    rows, permutations = [], []
    for chosen in primary.loc[primary.source.eq(SOURCE)].itertuples():
        archive = root/STUDY/chosen.role/SOURCE/'both'
        folder = root/OUTPUT/chosen.role
        run = read_json(folder/'run.json')
        assert (run['role'],run['source'],run['model'],run['mask'],run['n_test']) == (
            chosen.role, chosen.source, chosen.model, chosen.mask, chosen.n)
        assert run['permutations'] == IMPORTANCE_REPEATS
        assert run['trial'] == read_json(archive/'done.json')['trial']
        np.testing.assert_allclose([run['validation_log_mae'],run['test_log_mae']],
                                   [chosen.val,chosen.mae_log], rtol=0, atol=1e-12)
        baseline = pd.read_csv(archive/'forecasts.csv.gz',float_precision='round_trip')
        assert len(baseline) == chosen.n and baseline.y_hat.eq(0).sum() == run['test_zeros']
        local = pd.read_csv(folder/'shap_local.csv')
        summary = pd.read_csv(folder/'shap_summary.csv').set_index('group')
        groups = summary.index.tolist()
        assert local.test_row.is_unique and local.origin.value_counts().tolist() == [64,64]
        observed = baseline.iloc[local.test_row.to_numpy()]
        np.testing.assert_array_equal(local.origin,observed.t)
        np.testing.assert_allclose(local.forecast,observed.y_hat,atol=2e-6,rtol=0)
        np.testing.assert_allclose(local[groups].sum(axis=1)+local.reference,observed.y_hat,atol=2e-6,rtol=0)
        np.testing.assert_allclose(local[groups].abs().mean(), summary.mean_abs_shap, atol=1e-12)
        repeats = pd.read_csv(folder/'permutations.csv')
        assert repeats.role.eq(chosen.role).all() and repeats.source.eq(chosen.source).all()
        assert set(repeats.group)==set(groups) and not repeats.duplicated(['group','repeat']).any()
        assert set(repeats['repeat'])==set(range(IMPORTANCE_REPEATS)) and repeats.groupby('group').size().eq(IMPORTANCE_REPEATS).all()
        summary['delta_log_mae'] = repeats.groupby('group').delta_log_mae.mean()
        rows.append(summary.reset_index().assign(role=chosen.role,source=SOURCE,model=chosen.model,mask=chosen.mask))
        permutations.append(repeats.assign(model=chosen.model,mask=chosen.mask))
    assert len(rows)==2
    return {'importance.csv':pd.concat(rows,ignore_index=True).to_csv(index=False),
            'importance-permutations.csv':pd.concat(permutations,ignore_index=True).to_csv(index=False)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--role', choices=['pole','bramka'])
    args = parser.parse_args()
    for role in ([args.role] if args.role else ['pole','bramka']):
        run(args.root, args.out or args.root/OUTPUT, role)
