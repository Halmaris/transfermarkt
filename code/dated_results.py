"""Date-specific paired MAE contrasts and single-deal influence for the fee comparison."""
import numpy as np
import pandas as pd

from analyse import ROLES, intervals


def by_origin(test, role, baseline_error, model_error, split_entries=False):
    """Compare frozen forecasts on the same rows within each forecast origin."""
    frame = test[['h', 'tm_wpis_w_polroczu_h']].assign(baseline=baseline_error, model=model_error).reset_index()
    assert not frame.duplicated(['tm_id', 't']).any()
    assert np.isfinite(frame[['baseline', 'model']]).all().all()
    rows = []
    for origin, group in frame.groupby('t', sort=True):
        assert group.h.nunique() == 1 and origin < group.h.iloc[0]
        groups = [('all', group)]
        if split_entries:
            flag = group.tm_wpis_w_polroczu_h
            assert flag.isin([0, 1]).all()
            groups.extend([('new_entry', group.loc[flag.eq(1)]), ('carried', group.loc[flag.eq(0)])])
        for status, part in groups:
            assert len(part)
            gain = (part.baseline - part.model).to_numpy()
            estimate, lower, upper = intervals(part.tm_id, gain[:, None])[0]
            rows.append(dict(role=role, origin=origin, endpoint=part.h.iloc[0], status=status, n=len(part),
                             reference_mae_eur=part.baseline.mean(), model_mae_eur=part.model.mean(),
                             gain_eur=estimate, lower_eur=lower, upper_eur=upper))
    return rows


def fee_influence(fees):
    """Delete one transfer at a time, pooled and within each role and origin."""
    keys = ['tm_id', 't', 'transfer_date', 'role']
    deals = fees[keys + ['player', 'tm_eur_t', 'forecast', 'fee_eur']].copy().reset_index(drop=True)
    assert not deals.duplicated(keys).any() and deals.notna().all().all()
    assert np.isfinite(deals[['tm_eur_t', 'forecast', 'fee_eur']]).all().all()
    deals['gain_eur'] = (deals.tm_eur_t - deals.fee_eur).abs() - (deals.forecast - deals.fee_eur).abs()
    summaries = []
    groups = [(('pooled', 'all'), deals), *deals.groupby(['t', 'role'], sort=True)]
    for (origin, role), part in groups:
        gain = part.gain_eur
        n = len(gain)
        assert n > 1
        estimate = gain.mean()
        omitted = (gain.sum() - gain) / (n - 1)
        influence = (omitted - estimate).abs()
        idx = influence.idxmax()
        rounded = gain.round(2)
        non_ties = gain[rounded.ne(0)]
        col = 'after_deletion_pooled_eur' if origin == 'pooled' else 'after_deletion_in_stratum_eur'
        deals.loc[part.index, col] = omitted
        # All deals enter the mean and deletion analysis. Only the median conditions on non-ties.
        lower, upper = intervals(part.tm_id, gain.to_numpy()[:, None])[0, 1:]
        summaries.append(dict(origin=origin, role=role, n=n, wins=int(rounded.gt(0).sum()),
                              ties=int(rounded.eq(0).sum()), losses=int(rounded.lt(0).sum()),
                              non_ties=len(non_ties), mean_gain_eur=estimate, lower_eur=lower, upper_eur=upper,
                              median_non_ties_eur=non_ties.median(), omitted_tm_id=int(part.loc[idx, 'tm_id']),
                              omitted_player=part.loc[idx, 'player'], omitted_transfer_date=part.loc[idx, 'transfer_date'],
                              n_equally_influential=int(influence.eq(influence.max()).sum()),
                              after_omission_eur=omitted.loc[idx], min_after_omission_eur=omitted.min(),
                              max_after_omission_eur=omitted.max()))
    assert deals[['after_deletion_pooled_eur', 'after_deletion_in_stratum_eur']].notna().all().all()
    return pd.DataFrame(summaries), deals[keys + ['gain_eur', 'after_deletion_pooled_eur', 'after_deletion_in_stratum_eur']]


def exhibits(entries, heads, fees, numbers, row, table):
    """Build one appendix table and machine-readable results in unrounded euros."""
    summary, deletions = fee_influence(fees)
    pooled = summary.loc[summary.origin.eq('pooled')].iloc[0]
    np.testing.assert_allclose(pooled.mean_gain_eur / 1e6, numbers['FeeGain'])
    assert pooled.ties == int(numbers['FeeTies']) and pooled.wins == int(numbers['FeeWins'])
    for key, field in [('FeeMedianNonTies', 'median_non_ties_eur'), ('FeeAfterOmission', 'after_omission_eur'),
                       ('FeeMinOmission', 'min_after_omission_eur'), ('FeeMaxOmission', 'max_after_omission_eur')]:
        numbers[key] = f'{pooled[field] / 1e6:.3f}'
    numbers['FeeInfluentialPlayer'] = pooled.omitted_player
    names = {'pole': 'Outfield', 'bramka': 'GK', 'all': 'Both'}
    def origin_label(value):
        return 'Pooled' if value == 'pooled' else pd.Timestamp(value).strftime('%b %Y')
    def amount(value):
        return f'{value / 1000:,.1f}'
    def contrasts(frame):
        lines = []
        for role in ROLES:
            for z in frame.loc[frame.role.eq(role)].itertuples():
                cells = [names[role], origin_label(z.origin)]
                if z.status != 'all':
                    cells.append('New entry' if z.status == 'new_entry' else 'Carried')
                interval = f'{amount(z.gain_eur)} [{amount(z.lower_eur)}, {amount(z.upper_eur)}]'
                pair = (z.reference_mae_eur, z.model_mae_eur)
                mae = [r'\textbf{'+amount(v)+'}' if v < max(pair) else amount(v) for v in pair]
                lines.append(row(*cells, f'{z.n:,}', *mae, interval))
        return lines
    fee_rows = []
    for z in pd.concat([summary.loc[summary.role.eq(role)] for role in (*ROLES, 'all')]).itertuples():
        fee_rows.append(row(names[z.role], origin_label(z.origin), f'{z.wins}/{z.ties}/{z.losses}', amount(z.mean_gain_eur),
                            amount(z.median_non_ties_eur), amount(z.after_omission_eur), z.omitted_player))
    return {'source-entry-by-origin.csv': entries.to_csv(index=False), 'head-by-origin.csv': heads.to_csv(index=False),
            'fee-influence-by-origin.csv': summary.to_csv(index=False), 'fee-single-deletions.csv': deletions.to_csv(index=False),
            'dated-entries.tex': table('lllrrrr', ['Role','Origin','TM entry','$n$','TM + EA','Full','Gain [95\\% CI]'],
                                       contrasts(entries.loc[entries.status.ne('all')])),
            'dated-heads.tex': table('llrrrr', ['Role','Origin','$n$','Scalar','Mixture','Gain [95\\% CI]'], contrasts(heads)),
            'dated-fees.tex': table('llcrrrl', ['Role','Origin','W/T/L','Mean','Median','After deletion','Deal omitted'], fee_rows)}
