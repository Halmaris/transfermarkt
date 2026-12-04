"""Reconcile dated injury evidence and count past valuation changes."""

import argparse
from bisect import bisect_right
from datetime import date, timedelta
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from cechy_tm_modelu import ROOT, TRAUMA, injuries
from zbiory_modeli import KEY, ROLES, SPLITS, VARIANTS, write_csv

ONSET = ['tm_urazy_365', 'tm_dni_od_urazu']
EXTRA = ['tm_doniesienia_bez_daty_urazu_365', 'tm_dni_od_doniesienia_bez_daty_urazu']
DURATION = ['tm_dni_urazow_zakonczonych_365', 'tm_uraz_bez_powrotu_30']
PRICE = 'tm_liczba_zmian_wyceny_dotad'
DESCRIPTIONS = {
    ONSET[
        0
    ]: 'Liczba różnych dat potwierdzonego początku urazu w ostatnich 365 dniach; TM i dowody opublikowane do t.',
    ONSET[1]: 'Dni od ostatniego potwierdzonego początku urazu znanego do t; TM i źródła publiczne.',
    EXTRA[
        0
    ]: 'Liczba potwierdzonych epizodów bez znanej w t daty początku, po raz pierwszy opisanych w ostatnich 365 dniach. Brak doniesień w oknie = NA.',
    EXTRA[
        1
    ]: 'Dni od pierwszej datowanej publikacji o najnowszym epizodzie bez znanej daty początku. Brak takich epizodów = NA.',
    PRICE: 'Liczba różnic między kolejnymi dodatnimi, niesprzecznymi kwotami TM do t. Pierwsza kwota rozpoczyna historię; powtórzenie kwoty nie zwiększa licznika.',
}
# The pilot reports use Roman numerals for months.
LECH_TM = dict(
    zip(
        ('L-003', 'L-008', 'L-010', 'L-015', 'L-019', 'L-021', 'L-023', 'L-024', 'L-029', 'L-030', 'L-032'),
        (
            '2023-03-23',
            '2023-07-30',
            '2023-08-17',
            '2023-09-24',
            '2023-10-29',
            '2023-12-03',
            '2024-01-24',
            '2024-01-25',
            '2024-03-21',
            '2024-02-17',
            '2024-04-04',
        ),
    )
)
# Use documented onset dates without inferring them from absence duration.
PILOT_ONSET = {
    'L-008': '2023-07-28',
    'L-015': '2023-09-23',
    'L-019': '2023-10-28',
    'L-021': '2023-12-02',
    'L-023': '2024-01-18',
    'L-029': '2024-03-14',
    'L-032': '2024-04-01',
    'W-026': '2023-11-11',
}


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def ledger(root, tm):
    """Keep the injury onset and its first reported evidence distinct."""
    folder = root / 'Kontuzje'
    df = read(folder / 'audyt_poglebiony/zweryfikowane_braki_lacznie.csv')
    df['source_id'] = df.source_id.where(
        df.source_id.ne(''), df.collection + '-' + df.player_id + '-' + df.reported_date
    )
    df['known_onset_at'] = df.reported_date.where(df.documented_onset.ne(''), '')
    detail = read(folder / 'audyt_porownywalnosci/pochodzenie_dodatkowych_epizodow.csv')
    first = detail.loc[detail.reported_onset.ne('')].groupby('episode_id').first_report.min()
    k = df.source_id.isin(first.index)
    df.loc[k, 'known_onset_at'] = df.loc[k, 'source_id'].map(first)
    pzpn = read(folder / 'audyt_poglebiony/reprezentacje_polska/dodatkowe_ponad_345.csv').set_index('evidence_id')
    k = df.source_id.isin(pzpn.index) & df.documented_onset.ne('')
    # The federation sources do not date independent discovery of the onset.
    df.loc[k, 'known_onset_at'] = df.loc[k, 'source_id'].map(pzpn.last_publication)
    df['reliable_date'] = df.date_basis.eq('datowana publikacja')
    df['linked_tm_onset'] = ''
    df['linked_tm_end'] = ''
    df['in_baseline'] = False
    df['comparison'] = 'brak odpowiednika w lokalnych kopiach'
    pilot = json.loads((folder / 'zrodla/pilot_2023_24.json').read_text())
    updates = []
    for item in pilot['episodes']:
        if item['category'] != 'Uzupełnić':
            continue
        ref, pid = item['ref'], item['player_id']
        day = LECH_TM[ref] if ref in LECH_TM else re.search(r'\d{4}-\d{2}-\d{2}', item['tm'])[0]
        local = tm.loc[tm.player_id.eq(pid) & tm.from_date.eq(day)]
        if len(local) > 1 or (local.empty != (ref in ('L-003', 'L-030', 'L-032'))):
            raise ValueError(f'Niejednoznaczne odniesienie pilota do lokalnego TM: {ref}')
        links = [r for r in pilot['links'] if r['ref'] == ref and r['kind'] != 'Profil Transfermarkt']
        if not links:
            raise ValueError(f'Brak dowodu: {ref}')
        onset = PILOT_ONSET.get(ref, '')
        reported = item['date']
        latest = max([reported] + [s['date'] for s in links if re.fullmatch(r'\d{4}-\d{2}-\d{2}', s['date'] or '')])
        info = local.iloc[0] if len(local) else None
        updates.append(
            dict(
                collection='uzupełnienie pilota',
                player_id=pid,
                player=item['name'],
                source_id=ref,
                reported_date=reported,
                documented_onset=onset,
                known_onset_at=latest if onset else '',
                detail=item['info'],
                evidence=' | '.join(dict.fromkeys(r['url'] for r in links)),
                date_basis='datowana publikacja',
                reliable_date=True,
                linked_tm_onset=day if info is not None else '',
                linked_tm_end=info.end_date if info is not None else '',
                in_baseline=bool(TRAUMA.search(info.reason)) if info is not None else False,
                comparison='uzupełnienie lokalnego wpisu'
                if info is not None
                else 'uzupełnienie publicznego TM; brak wpisu lokalnego',
            )
        )
    df = pd.concat([df, pd.DataFrame(updates)], ignore_index=True)
    # A single club report can cover several players.
    df['publication_id'] = df.source_id
    shared = df.source_id.duplicated(keep=False)
    df.loc[shared, 'source_id'] = df.loc[shared, 'source_id'] + '-' + df.loc[shared, 'player_id']
    if df.source_id.duplicated().any() or (df.documented_onset > df.known_onset_at).any():
        raise ValueError('Niejednoznaczny klucz epizodu lub błędna chronologia.')
    return df


def past_prices(path):
    """Count changes between unambiguous positive quotations."""
    df = pd.read_csv(
        path,
        usecols=['player_id', 'date', 'market_value_in_eur', 'conflicting_value_same_day'],
        dtype={'player_id': str, 'date': str},
    )
    df = df[df.market_value_in_eur.gt(0) & df.conflicting_value_same_day.eq(0)].sort_values(['player_id', 'date'])
    if df.duplicated(['player_id', 'date']).any():
        raise ValueError('Więcej niż jedna kwota dzienna.')
    before = df.groupby('player_id', sort=False).market_value_in_eur.shift()
    changes = df[before.notna() & df.market_value_in_eur.ne(before)]
    return changes.groupby('player_id', sort=False).date.agg(list).to_dict()


def features(origins, reports, tm):
    """Count distinct onsets and use dated evidence for completed absences."""
    evidence = reports[reports.reliable_date].groupby('player_id', sort=False)
    by_player = {pid: list(g.itertuples()) for pid, g in evidence}
    traumatic = tm.loc[tm.reason.str.contains(TRAUMA) & tm.from_date.ne('')]
    tm_hist = {pid: list(g.itertuples()) for pid, g in traumatic.groupby('player_id')}
    fields = ONSET + DURATION + EXTRA
    output, uses = [], []
    for pid, t in origins:
        if pid not in by_player:
            continue
        rows = [r for r in by_player[pid] if r.reported_date <= t]
        if not rows:
            continue
        today = date.fromisoformat(t)
        d365, d30 = [(today - timedelta(days=n - 1)).isoformat() for n in (365, 30)]
        # Multiple return dates can accompany the same onset.
        # Count distinct onset dates in both versions of the injury history.
        intervals = {(r.from_date, r.end_date) for r in tm_hist.get(pid, []) if r.from_date <= t}
        starts = {a for a, b in intervals}
        undated = []
        for r in rows:
            onset = r.documented_onset if r.known_onset_at and r.known_onset_at <= t else ''
            original = r.linked_tm_onset
            tm_known = bool(original and original <= t)
            if original and tm_known:
                # External evidence can correct the TM onset of an existing episode.
                actual = onset or original
                if r.in_baseline and actual != original:
                    intervals.discard((original, r.linked_tm_end))
                    if not any(a == original for a, b in intervals):
                        starts.discard(original)
                starts.add(actual)
                intervals.add((actual, r.linked_tm_end))
            elif onset:
                starts.add(onset)
            else:
                undated.append(r.reported_date)
            uses.append((pid, t, r.source_id, onset, original if tm_known else ''))
        iv = [SimpleNamespace(from_date=a, end_date=b) for a, b in sorted(intervals)]
        out = injuries(iv, t, d365, d30)
        if starts:
            out['dni_od_urazu'] = (today - date.fromisoformat(max(starts))).days
            out['urazy_365'] = sum(d >= d365 for d in starts) or None
        unknown_window = sum(d >= d365 for d in undated)
        out['doniesienia_bez_daty_urazu_365'] = unknown_window or None
        out['dni_od_doniesienia_bez_daty_urazu'] = (
            (today - date.fromisoformat(max(undated))).days if undated else None
        )
        output.append([pid, t, *[out.get(c[3:]) for c in fields]])
    return (
        pd.DataFrame(output, columns=KEY + fields).set_index(KEY, verify_integrity=True).astype(float),
        pd.DataFrame(uses, columns=KEY + ['source_id', 'poczatek_znany_w_t', 'powiazany_poczatek_tm_w_t']),
    )


def publish(root, out):
    base = root / 'Modele/zbiory'
    control = out / 'polrocze_tm/zbiory'
    control.parent.mkdir(parents=True, exist_ok=True)
    if not control.exists():
        control.symlink_to(base, target_is_directory=True)
    if control.resolve() != base.resolve():
        raise ValueError('Niewłaściwy katalog bazowy.')
    tm = read(root / 'Transfermarkt/do_2026-06-30/absencje.csv.gz')
    audit = ledger(root, tm)
    blocks = {}
    for group in ROLES:
        for split in SPLITS:
            directory = base / group / split
            x = read(directory / 'X_tm.csv.gz').set_index(KEY, verify_integrity=True)
            y = read(directory / 'wynik.csv.gz').set_index(KEY, verify_integrity=True)
            if not x.index.equals(y.index):
                raise ValueError('Niepasujące klucze X/Y.')
            blocks[group, split] = x
    idx = pd.concat(blocks.values(), verify_integrity=True).index
    extras, used = features(idx, audit, tm)
    hist = past_prices(root / 'Transfermarkt/do_2026-06-30/wyceny.csv.gz')
    audit_folder = out / 'audyt_urazow'
    audit_folder.mkdir(exist_ok=True)
    used.to_csv(audit_folder / 'epizody_w_dacie_prognozy.csv.gz', index=False)
    keys = set(idx.get_level_values('tm_id'))
    audit['obecny_w_panelu'] = audit.player_id.isin(keys)
    audit['liczba_obserwacji_z_dowodem'] = audit.source_id.map(used.source_id.value_counts()).fillna(0).astype(int)
    audit.to_csv(audit_folder / 'rejestr_i_wykorzystanie.csv', index=False)
    audit.groupby(['collection', 'comparison', 'reliable_date']).agg(
        epizody=('source_id', 'size'),
        w_panelu=('obecny_w_panelu', 'sum'),
        znane_w_min_jednej_dacie=('liczba_obserwacji_z_dowodem', lambda x: x.gt(0).sum()),
    ).to_csv(audit_folder / 'pokrycie_zrodel.csv')
    impact = []
    field_impact = []
    source_dictionary = read(base / 'slownik_cech.csv')
    for with_price, case in [(False, 'polrocze_urazy'), (True, 'polrocze_urazy_historia')]:
        final = out / case
        final.mkdir(exist_ok=True)
        if (final / 'zbiory').exists():
            raise FileExistsError(final / 'zbiory')
        with TemporaryDirectory(dir=final) as work:
            stage = Path(work) / 'zbiory'
            stage.mkdir()
            fields = EXTRA + ([PRICE] if with_price else [])
            dictionary = source_dictionary.copy()
            for col in ONSET:
                dictionary.loc[dictionary.field.eq(col), 'opis'] = DESCRIPTIONS[col]
            metadata = pd.DataFrame(
                [
                    dict(field=c, group='wspolne', opis=DESCRIPTIONS[c], type='numeric', table='tm', jednostka='')
                    for c in fields
                ]
            )
            dictionary = pd.concat(
                [dictionary[dictionary.table.eq('tm')], metadata, dictionary[~dictionary.table.eq('tm')]],
                ignore_index=True,
            )
            dictionary.to_csv(stage / 'slownik_cech.csv', index=False)
            missing = read(base / 'braki_cech.csv')
            counts = pd.read_csv(base / 'liczebnosci.csv')
            counts['cechy'] += len(fields)
            counts.to_csv(stage / 'liczebnosci.csv', index=False)
            new_missing = []
            for (group, split), initial in blocks.items():
                dest = stage / group / split
                dest.mkdir(parents=True)
                source = base / group / split
                for name in ('wynik.csv.gz', 'mecze_statsbomb.csv.gz'):
                    (dest / name).symlink_to(source / name)
                active = initial.index.intersection(extras.index)
                f = initial[ONSET + DURATION].apply(pd.to_numeric)
                for c in EXTRA:
                    f[c] = np.nan
                f.loc[active, ONSET + DURATION + EXTRA] = extras.loc[active, ONSET + DURATION + EXTRA]
                if with_price:
                    f[PRICE] = [bisect_right(hist.get(pid, []), day) for pid, day in initial.index]
                if not with_price:
                    prev = initial[ONSET + DURATION].apply(pd.to_numeric)
                    for col in EXTRA:
                        prev[col] = np.nan
                    difference = ~(prev.eq(f) | (prev.isna() & f.isna()))
                    affected = difference.any(axis=1)
                    impact.append(
                        (
                            group,
                            split,
                            len(initial),
                            len(active),
                            int(affected.sum()),
                            initial.index[affected].get_level_values('tm_id').nunique(),
                        )
                    )
                    field_impact.extend((group, split, k, int(v)) for k, v in difference.sum().items())
                for c in f:
                    term = (group, split, c, len(f), f[c].isna().sum(), f[c].nunique())
                    if c in fields:
                        new_missing.append(term)
                    else:
                        missing.loc[
                            missing.grupa.eq(group) & missing.zbior.eq(split) & missing.cecha.eq(c),
                            ['braki', 'rozne_wartosci'],
                        ] = [str(term[-2]), str(term[-1])]
                for variant, tables in VARIANTS.items():
                    x = read(source / f'X_{variant}.csv.gz').set_index(KEY, verify_integrity=True)
                    if not x.index.equals(initial.index):
                        raise ValueError(f'Inne obserwacje w {variant}.')
                    x = pd.concat([x.drop(columns=ONSET + DURATION), f.astype('Int64').astype('string')], axis=1)
                    cols = dictionary.loc[
                        dictionary.table.isin(tables) & dictionary.group.isin(['wspolne', group]), 'field'
                    ].tolist()
                    if set(x) != set(cols):
                        raise ValueError('Rozbieżność słownika i kolumn.')
                    write_csv(x[cols].reset_index(), dest, f'X_{variant}.csv.gz')
            pd.concat([missing, pd.DataFrame(new_missing, columns=missing.columns)], ignore_index=True).to_csv(
                stage / 'braki_cech.csv', index=False
            )
            stage.replace(final / 'zbiory')
        print('Opublikowano', final / 'zbiory', flush=True)
    df = pd.DataFrame(
        impact, columns=['grupa', 'zbior', 'obserwacje', 'z_dowodem', 'zmienione_obserwacje', 'zmienieni_zawodnicy']
    )
    df.to_csv(audit_folder / 'wplyw_na_obserwacje.csv', index=False)
    pd.DataFrame(field_impact, columns=['grupa', 'zbior', 'cecha', 'zmienione']).to_csv(
        audit_folder / 'wplyw_na_cechy.csv', index=False
    )
    print(df.to_string(index=False), flush=True)


def validate(root, out):
    """Check the contribution of independently updated episodes."""
    base = out / 'polrocze_tm/zbiory'
    enriched = out / 'polrocze_urazy/zbiory'
    with_history = out / 'polrocze_urazy_historia/zbiory'
    audit_folder = out / 'audyt_urazow'
    source = read(audit_folder / 'rejestr_i_wykorzystanie.csv')
    source['reliable_date'] = source.reliable_date.eq('True')
    source['in_baseline'] = source.in_baseline.eq('True')
    published = read(audit_folder / 'epizody_w_dacie_prognozy.csv.gz')
    proof = published.merge(source, on='source_id', validate='many_to_one')
    assert len(proof) == len(published) and not proof.duplicated(KEY + ['source_id']).any()
    assert (proof.tm_id == proof.player_id).all() and proof.reliable_date.all()
    assert (proof.reported_date <= proof.t).all() and (proof.powiazany_poczatek_tm_w_t <= proof.t).all()
    dated = proof.poczatek_znany_w_t.ne('')
    assert (proof.loc[dated, 'known_onset_at'] <= proof.loc[dated, 't']).all()
    assert (proof.loc[dated, 'documented_onset'] == proof.loc[dated, 'poczatek_znany_w_t']).all()
    tm = read(root / 'Transfermarkt/do_2026-06-30/absencje.csv.gz')
    no_pilot = source.loc[source.collection.ne('uzupełnienie pilota')]
    report = []
    for group in ROLES:
        for split in SPLITS:
            folder = Path(group) / split
            original = read(base / folder / 'X_tm.csv.gz').set_index(KEY)
            actual = read(enriched / folder / 'X_tm.csv.gz').set_index(KEY)
            target = read(base / folder / 'wynik.csv.gz').set_index(KEY)
            assert len(actual) == len(target) and target.index.is_unique and original.index.equals(target.index)
            for version in (enriched, with_history):
                for name in ('wynik.csv.gz', 'mecze_statsbomb.csv.gz'):
                    assert (base / folder / name).samefile(version / folder / name)
            for name in VARIANTS:
                fname = f'X_{name}.csv.gz'
                old, new, history = [read(d / folder / fname).set_index(KEY) for d in (base, enriched, with_history)]
                unchanged = old.columns.difference(ONSET + DURATION)
                assert old[unchanged].equals(new[unchanged]) and new.equals(history.drop(columns=[PRICE]))
                assert new[actual.columns].equals(actual)
            ref = original[ONSET + DURATION].apply(pd.to_numeric)
            for col in EXTRA:
                ref[col] = np.nan
            without, _ = features(ref.index, no_pilot, tm)
            ref.loc[without.index] = without[ref.columns]
            full = actual[ref.columns].apply(pd.to_numeric)
            diff = ~(ref.eq(full) | (ref.isna() & full.isna()))
            changes = pd.to_numeric(history[PRICE])
            assert changes.notna().all() and changes.ge(0).all()
            evidence = proof.set_index(KEY).loc[lambda d: d.index.isin(ref.index)]
            report.append(
                dict(
                    grupa=group,
                    zbior=split,
                    obserwacje=len(original),
                    unikalne_epizody=evidence.source_id.nunique(),
                    uzupelnienia_pilota=evidence.loc[
                        evidence.collection.eq('uzupełnienie pilota'), 'source_id'
                    ].nunique(),
                    obserwacje_z_zmieniona_cecha_dzieki_uzupelnieniom=diff.any(axis=1).sum(),
                    mediana_wczesniejszych_zmian=changes.median(),
                    q25_wczesniejszych_zmian=changes.quantile(0.25),
                    q75_wczesniejszych_zmian=changes.quantile(0.75),
                    bez_wczesniejszej_zmiany=changes.eq(0).sum(),
                )
            )
    pd.DataFrame(report).to_csv(audit_folder / 'kontrola_macierzy_i_wklad_pilota.csv', index=False)
    print(pd.DataFrame(report).to_string(index=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--out', type=Path)
    p.add_argument('--sprawdz', action='store_true', help='Sprawdź kompletne, wcześniej zapisane macierze.')
    args = p.parse_args()
    out = args.out or args.root / 'Eksperyment_100'
    if not args.sprawdz:
        publish(args.root, out)
    validate(args.root, out)
