"""Select individual models on validation before scoring the four source bundles."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from analyse import CASE, METRICS, NEW, ROLES, SOURCES, forecast, intervals, losses, read_json, scores
from dated_results import by_origin
from direction_model import STUDY as TABULAR
from direction_sequences import STUDY as RECURRENT, jobs
from sequence_results import load_fit


def candidates(root):
    # Only identities, masks and validation losses enter the selection register.
    columns = ['badanie', 'proba', 'scenariusz', 'grupa', 'wariant', 'metoda', 'wejscie', 'mae_log_walidacja']
    original = pd.read_csv(root / NEW / 'porownanie_440/metryki.csv', usecols=columns)
    original = original.query("badanie==@CASE and proba=='wszystkie' and scenariusz=='uzupelnione'")
    rows = [dict(role=r.grupa, source=r.wariant, model=r.metoda, mask=r.wejscie, val=r.mae_log_walidacja)
            for r in original.itertuples()]
    eligible = [(r, s, 'tabular') for r in ROLES for s in SOURCES] + list(jobs())
    for role, source, branch in eligible:
        directory = root / TABULAR / role / source if branch == 'tabular' else root / RECURRENT / role / source / branch
        meta = read_json(directory/'done.json')
        assert (meta['role'], meta['source'], meta.get('branch', 'tabular')) == (role, source, branch)
        rows.append(dict(role=role, source=source, model='mixture_'+branch, mask=meta['regime'], val=meta['val_log_mae']))
    data = pd.DataFrame(rows)
    assert np.isfinite(data.val).all() and not data.duplicated(['role','source','model','mask']).any()
    assert len(original) == 88 and len(eligible) == 24
    data['selected'] = data.val.eq(data.groupby(['role','source']).val.transform('min'))
    assert data.groupby(['role','source']).selected.sum().eq(1).all()
    return data


def comparison(root, cohorts):
    all_models = candidates(root)
    winners = all_models.loc[all_models.selected].set_index(['role','source'])
    rows, comparisons, entry_rows, dated = [], {}, [], []
    for role in ROLES:
        test = cohorts[CASE,role]['testowy']
        validation = cohorts[CASE,role]['walidacyjny']
        errors = {}
        for source in ('persistence', *SOURCES):
            if source == 'persistence':
                model, mask, val = 'persistence', '', np.abs(validation.y).mean()
                pred = np.zeros(len(test))
            else:
                z = winners.loc[role,source]
                model, mask, val = z.model, z['mask'], z.val
                if model.startswith('mixture_'):
                    branch = model.removeprefix('mixture_')
                    directory = root/TABULAR/role/source if branch=='tabular' else root/RECURRENT/role/source/branch
                    meta, pred_frame = load_fit(directory, test)
                    assert meta['val_log_mae'] == val
                    pred = pred_frame.y_hat.to_numpy()
                else:
                    spec = SimpleNamespace(badanie=CASE, grupa=role, wariant=source, metoda=model, wejscie=mask)
                    pred, _ = forecast(root/NEW, spec, test)
            raw = losses(test, pred)
            errors[source] = raw[:,0]
            rows.append(dict(role=role, source=source, model=model, mask=mask, val=val, n=len(test), **dict(zip(METRICS,scores(raw)))))
        pairs = [('EA','tm_fifa','tm'), ('Events','tm_statsbomb','tm'),
                 ('EA | events','tm_fifa_statsbomb','tm_statsbomb'), ('Events | EA','tm_fifa_statsbomb','tm_fifa')]
        delta = np.column_stack([errors[new]-errors[base] for _,new,base in pairs])
        limits = intervals(test.index.get_level_values('tm_id'), delta)
        comparisons[role] = dict(zip([p[0] for p in pairs],limits))
        # The archived endpoint flag is used only after the forecasts have been scored.
        entry = test.tm_wpis_w_polroczu_h
        assert entry.isin([0,1]).all()
        np.testing.assert_array_equal(test.loc[entry.eq(0),'tm_eur_h'],test.loc[entry.eq(0),'tm_eur_t'])
        gain = errors['tm_fifa']-errors['tm_fifa_statsbomb']
        dated.extend(by_origin(test,role,errors['tm_fifa'],errors['tm_fifa_statsbomb'],split_entries=True))
        for flag,group in [(1,'new_entry'),(0,'carried')]:
            keep=entry.eq(flag).to_numpy()
            value,lo,hi=intervals(test.index.get_level_values('tm_id')[keep],gain[keep,None])[0]
            entry_rows.append(dict(role=role,endpoint=group,n=int(keep.sum()),gain_eur=value,lower_eur=lo,upper_eur=hi,
                                   **{name+'_mae_eur':float(err[keep].mean()) for name,err in errors.items()}))
        np.testing.assert_allclose(np.average([d['gain_eur'] for d in entry_rows[-2:]],
                                              weights=[d['n'] for d in entry_rows[-2:]]),-comparisons[role]['Events | EA'][0])
    return all_models, pd.DataFrame(rows), comparisons, pd.DataFrame(entry_rows), pd.DataFrame(dated)
