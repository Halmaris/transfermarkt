"""Typeset the paired ensemble comparison from archived six-month forecasts."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from analyse import ROLES, SOURCES, intervals, losses, scores
from ensemble_weights import METRICS, WEIGHTS, compare


def exhibits(root, numbers, row, labels):
    folder = root / 'Ensemble_z_zachowaniem_zera'
    summary = pd.read_csv(folder / 'wyniki.csv').set_index(['grupa', 'wariant'], verify_integrity=True)
    forecasts = pd.read_csv(folder / 'prognozy.csv.gz', float_precision='round_trip')
    assert set(summary.index) == {(role, source) for role in ROLES for source in SOURCES}
    assert not forecasts.duplicated(['grupa', 'wariant', 'zbior', 'tm_id', 't']).any()
    groups = forecasts.groupby(['grupa', 'wariant', 'zbior'])
    lines = [r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}', r'\toprule',
             row(r'\theadspan{Role}', r'\theadspan{Inputs}', r'\theadspan{$w_{\mathrm N}$}', *(r'\multicolumn{2}{c}{' + name + r' $\downarrow$}' for name in ('MAE', 'RMSE', 'MAPE'))),
             r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}',
             row('', '', '', *(['Net', 'Ens.'] * 3)), r'\midrule']
    for role in ROLES:
        for source in SOURCES:
            s = summary.loc[role, source]
            weight = s.waga_sieci
            assert 0 <= weight <= 1
            for split in ('walidacja', 'test'):
                data = groups.get_group((role, source, split))
                assert len(data) == s['n_' + split]
                net = data['sieć'].to_numpy()
                classical = data[['gam', 'catboost', 'rf']].mean(axis=1).to_numpy()
                def blend(w):
                    return np.where(net == 0., 0., w * net + (1. - w) * classical)
                np.testing.assert_allclose(data.ensemble, blend(weight), rtol=0, atol=1e-12)
                if split == 'walidacja':
                    def loss(w):
                        return np.abs(data.y.to_numpy() - blend(w)).mean()
                    best = minimize_scalar(loss, bounds=(0, 1), method='bounded', options={'xatol': 1e-12})
                    assert best.success
                    np.testing.assert_allclose(loss(weight), min(best.fun, loss(0), loss(1)), rtol=0, atol=1e-11)
            net_loss, ensemble_loss = [losses(data, p) for p in (net, data.ensemble.to_numpy())]
            pair = np.column_stack((scores(net_loss)[:3], scores(ensemble_loss)[:3]))
            expected = [[s[f'{metric}_{model}'] for model in ('siec', 'ensemble')] for metric in ('mae_eur', 'rmse_eur', 'mape_proc')]
            np.testing.assert_allclose(pair, expected, rtol=1e-10)
            delta = intervals(data.tm_id, (ensemble_loss[:, 0] - net_loss[:, 0])[:, None])[0]
            np.testing.assert_allclose(delta, [s.delta_mae_eur, s.dol_95_delta_mae_eur, s.gora_95_delta_mae_eur], atol=1e-6)
            if role == 'bramka' and source == SOURCES[-1]:
                for key, amount in zip(('EnsembleGain', 'EnsembleLow', 'EnsembleHigh'), -delta[[0, 2, 1]] / 1000):
                    numbers[key] = amount
            values = []
            for (a, b), scale, digits in zip(pair, (1000, 1000, 1), (1, 1, 2)):
                for value in (a, b):
                    cell = f'{value/scale:,.{digits}f}'
                    values.append(r'\textbf{' + cell + '}' if a != b and value == min(a, b) else cell)
            role_label = 'Outfield' if role == 'pole' else 'GK'
            lines.append(row(role_label if source == 'tm' else '', labels[source], f'{weight:.4f}', *values))
        if role == ROLES[0]:
            lines.append(r'\addlinespace')
    lines.extend([r'\bottomrule', r'\end{tabular*}'])
    return {'ensemble.tex': '\n'.join(lines) + '\n', 'ensemble-summary.csv': (folder / 'wyniki.csv').read_text(),
            **four_weight_panel(root, row, labels)}


def four_weight_panel(root, row, labels):
    results, _ = compare(root)
    path = root / 'Ensemble_cztery_wagi/wyniki.csv'
    saved = pd.read_csv(path)
    pd.testing.assert_frame_equal(results, saved, check_exact=False, rtol=1e-10, atol=1e-7)
    lines = [r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}', r'\toprule',
             row(r'\theadspan{Role}', r'\theadspan{Inputs}', r'\multicolumn{4}{c}{Weights on predicted revisions}', r'\multicolumn{3}{c}{Change in test error}'),
             r'\cmidrule(lr){3-6}\cmidrule(l){7-9}',
             row('', '', 'Net', 'GAM', 'CatBoost', 'RF', *[m + r' $\downarrow$' for m in ('MAE', 'RMSE', 'MAPE')]), r'\midrule']
    for r in results.to_dict('records'):
        start = r['wariant'] == 'tm'
        if start and r['grupa'] == 'bramka':
            lines.append(r'\addlinespace')
        role = 'GK' if r['grupa'] == 'bramka' else 'Outfield'
        cells = [f'{r[k]:.4f}' for k in WEIGHTS]
        for metric, scale, places in zip(METRICS, (1000, 1000, 1), (1, 1, 2)):
            delta = r['delta_' + metric] / scale
            text = f'{delta:+.{places}f}'
            cells.append(r'\textbf{' + text + '}' if delta < 0 else text)
        lines.append(row(role if start else '', labels[r['wariant']], *cells))
    lines.extend([r'\bottomrule', r'\end{tabular*}'])
    return {'ensemble-four.tex': '\n'.join(lines) + '\n', 'ensemble-four-summary.csv': path.read_text()}
