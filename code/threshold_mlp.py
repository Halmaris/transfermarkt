"""A validation-calibrated zero threshold for the scalar tabular MLP."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from analyse import CASE, KEY, METRICS, NEW, ROLES, SOURCES, forecast, intervals, losses, read_json, scores
from direction_model import STUDY, reference
from sequence_results import load_fit

OUTPUT = 'MLP_prog_zerowania'
VALIDATION = 'prognozy_walidacyjne.csv.gz'


def validation_predictions(root, out):
    """Recreate the validation predictions from training only, using the archived trial and mask."""
    exp = root/NEW
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from siec_wyceny import dopasuj
    from strojenie_optuna import wczytaj_zbior
    torch.set_num_threads(1)
    frames = []
    for role in ROLES:
        for source in SOURCES:
            ref = reference(exp, role, source)
            folder = exp/CASE/'porownanie'/role/source/'mlp'/ref.wejscie
            params = read_json(folder/'parametry.json')
            run = read_json(folder/'gotowe.json')
            mask = exp/CASE/'selekcja_lasso' if ref.wejscie == 'lasso' else None
            inputs = dict(folder_selekcji=mask, etap='strojenie' if mask else None)
            data = exp/'dane'/CASE/'zbiory'
            train, y, _ = wczytaj_zbior(data, role, source, 'uczacy', **inputs)
            val, yv, _ = wczytaj_zbior(data, role, source, 'walidacyjny', **inputs)
            assert y.h.max() <= yv.index.get_level_values('t').min() and y.index.intersection(yv.index).empty
            assert int(ref.indeks_proby) == params['indeks_proby'] and run['n_trials'] == 100
            pred = dopasuj('mlp', params['wybrane'], train, y.y, val, seed=run['seed']).astype('float64')
            mae = np.abs(pred-yv.y.to_numpy()).mean()
            np.testing.assert_allclose(mae, [ref.mae_log_walidacja, params['mae_log_walidacja']], atol=1e-8, rtol=0)
            frames.append(yv[['y']].assign(role=role, source=source, mask=ref.wejscie, scalar=pred))
            print(role, source, ref.wejscie, 'validation log MAE', mae, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    staging = out/'validation.tmp.gz'
    pd.concat(frames).to_csv(staging)
    staging.replace(out/VALIDATION)


def choose_threshold(y, pred):
    """Minimise validation absolute log error over all distinct threshold decisions."""
    y, pred = np.asarray(y), np.asarray(pred)
    assert len(y) and y.shape == pred.shape and np.isfinite([y,pred]).all()
    order = np.argsort(abs(pred), kind='stable')
    magnitude = abs(pred[order])
    # Crossing a tied magnitude switches every observation at that magnitude together.
    delta = np.abs(y[order])-np.abs(y[order]-pred[order])
    ends = np.r_[magnitude[1:] != magnitude[:-1], True] & (magnitude > 0)
    thresholds = np.r_[0., magnitude[ends]]
    extra_loss = np.r_[0., np.cumsum(delta, dtype=np.longdouble)[ends]]
    return float(thresholds[np.argmin(extra_loss)])


def exhibits(root, cohorts, row, labels):
    val = pd.read_csv(root/OUTPUT/VALIDATION, float_precision='round_trip')
    assert set(val.groupby(['role','source']).groups) == {(r,s) for r in ROLES for s in SOURCES}
    records, comparisons, lines = [], [], []
    for role in ROLES:
        lines.append(row(r'\multicolumn{11}{@{}l}{\itshape '+('Outfield' if role=='pole' else 'Goalkeepers')+'}'))
        test = cohorts[CASE,role]['testowy']
        target = cohorts[CASE,role]['walidacyjny']
        assert target.h.max() <= test.index.get_level_values('t').min()
        for source in SOURCES:
            v = val.loc[val.role.eq(role) & val.source.eq(source)].set_index(KEY,verify_integrity=True).sort_index()
            pd.testing.assert_index_equal(v.index, target.index)
            np.testing.assert_allclose(v.y, target.y, atol=1e-12)
            ref = reference(root/NEW,role,source)
            assert v['mask'].eq(ref.wejscie).all()
            p, y = v.scalar.to_numpy(), target.y.to_numpy()
            scalar_val = np.abs(y-p).mean()
            np.testing.assert_allclose(scalar_val, ref.mae_log_walidacja, atol=1e-8, rtol=0)
            tau = choose_threshold(y,p)
            gated_val = np.abs(y-np.where(abs(p)<=tau,0.,p)).mean()
            assert gated_val <= scalar_val+1e-12
            ordinary, _ = forecast(root/NEW,ref,test)
            meta, mixture = load_fit(root/STUDY/role/source,test)
            assert ref.wejscie == meta['regime']
            models = [ordinary, np.where(abs(ordinary)<=tau,0.,ordinary), mixture.y_hat.to_numpy()]
            errors = [losses(test,z) for z in models]
            metrics = np.array([scores(e) for e in errors])
            for method, vloss, z, scoreset in zip(('scalar','threshold','mixture'),
                    (scalar_val,gated_val,meta['val_log_mae']),models,metrics):
                records.append(dict(role=role,source=source,model=method,mask=ref.wejscie,
                                    threshold=tau if method=='threshold' else np.nan,
                                    validation_log_mae=vloss,n_validation=len(v),n_test=len(test),
                                    n_zero=int((z==0).sum()),**dict(zip(METRICS,scoreset))))
            d = np.column_stack([errors[1][:,0]-errors[0][:,0],errors[1][:,0]-errors[2][:,0]])
            for other,(est,lo,hi) in zip(('scalar','mixture'),intervals(test.index.get_level_values('tm_id'),d)):
                comparisons.append(dict(role=role,source=source,reference=other,threshold_minus_reference_mae=est,
                                        lower_eur=lo,upper_eur=hi))
            cells = [labels[source], f'{tau:.4f}']
            for j in range(3):
                for value in metrics[:,j]:
                    s = f'{value/1e6:.3f}' if j<2 else f'{value:.2f}'
                    cells.append(r'\textbf{'+s+'}' if value==metrics[:,j].min() else s)
            lines.append(row(*cells))
        lines.append(r'\addlinespace')
    grouped = [r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lr*{9}{r}@{}}', r'\toprule',
               row(r'\theadspan{Inputs}',r'\theadspan{$\tau$}',r'\multicolumn{3}{c}{MAE $\downarrow$}',
                   r'\multicolumn{3}{c}{RMSE $\downarrow$}',r'\multicolumn{3}{c}{MAPE $\downarrow$}'),
               r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}',
               row('','',*(['MLP','Thr.','Mix.']*3)),r'\midrule',*lines[:-1],r'\bottomrule',r'\end{tabular*}']
    return {'threshold.tex':'\n'.join(grouped)+'\n','threshold-metrics.csv':pd.DataFrame(records).to_csv(index=False),
            'threshold-contrasts.csv':pd.DataFrame(comparisons).to_csv(index=False)}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path)
    opt=cli.parse_args()
    validation_predictions(opt.root,opt.out or opt.root/OUTPUT)
