"""Construct half-year player observations on common source coverage."""

import argparse
import csv
import gzip
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date
from math import log
from pathlib import Path


BASE = Path(__file__).resolve().parents[1] / 'private/data'
LAST_ORIGIN = '2025-12-31'


def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def half_end(day):
    return day[:4] + ('-06-30' if day[5:7] <= '06' else '-12-31')


def next_half(end):
    if end.endswith('-06-30'):
        return end[:4] + '-12-31'
    return str(int(end[:4]) + 1) + '-06-30'


def split(end):
    if end < '2024-01-01':
        return 'uczący'
    if end < '2025-01-01':
        return 'walidacyjny'
    return 'testowy'


def appearances(path):
    # Count a player–match appearance once across eligible competitions.
    matches = defaultdict(set)
    for r in rows(path):
        end = half_end(r['sb_date'])
        if end <= LAST_ORIGIN:
            matches[r['tm_id'], end].add(r['match_id'])
    return matches


def price_history(path, players):
    # Preserve zero source quotations for audit.
    prices = defaultdict(dict)
    for r in rows(path):
        pid = r['player_id']
        if pid in players:
            value = None if r['conflicting_value_same_day'] == '1' else int(r['market_value_in_eur'])
            prices[pid][r['date']] = value
    raw = {p: (sorted(v), v) for p, v in prices.items()}
    # Use the latest available amount and leave same-day conflicts unresolved.
    usable = {p: ([d for d in days if v[d] != 0], v) for p, (days, v) in raw.items()}
    return usable, raw


def rating_history(path, players):
    # Retain the latest eligible snapshot within each half-year.
    ratings = defaultdict(dict)
    for r in rows(path):
        pid, day = r['tm_id'], r['fifa_date']
        if pid not in players or day > LAST_ORIGIN:
            continue
        end = half_end(day)
        val = day, r['fifa_id'], r['position']
        current = ratings[pid].get(end)
        if current is None or day > current[0]:
            ratings[pid][end] = val
        elif current[0] == day and current != val:
            raise ValueError(f'Sprzeczne oceny FIFA dla {pid} w dniu {day}')
    return {p: (sorted(v), v) for p, v in ratings.items()}


def asof(history, pid, day):
    days, values = history.get(pid, ([], {}))
    i = bisect_right(days, day) - 1
    return (days[i], values[days[i]]) if i >= 0 else ('', None)


def price_state(day, value):
    if not day:
        return 'brak_wyceny'
    if value is None:
        return 'konflikt_kwot'
    if value <= 0:
        return 'kwota_niedodatnia'
    return ''


def panel(matches, prices, raw_prices, ratings, max_age):
    for pid, end in sorted(matches, key=lambda k: (k[1], int(k[0]))):
        horizon = next_half(end)
        start_day, start_value = asof(prices, pid, end)
        target_day, target_value = asof(prices, pid, horizon)
        raw_start_day, raw_start = asof(raw_prices, pid, end)
        raw_target_day, raw_target = asof(raw_prices, pid, horizon)
        _, rating = asof(ratings, pid, end)
        fifa_day, fifa_id, role = rating or ('', '', '')
        fifa_age = (date.fromisoformat(end) - date.fromisoformat(fifa_day)).days if fifa_day else None
        reason = price_state(start_day, start_value)
        status = f'start_{reason}' if reason else ''
        if not status:
            reason = price_state(target_day, target_value)
            status = f'cel_{reason}' if reason else ''
        if not status and not rating:
            status = 'brak_oceny_FIFA'
        if not status and max_age is not None and fifa_age > max_age:
            status = 'stara_ocena_FIFA'
        if not status and not role:
            status = 'brak_pozycji_FIFA'
        group = ('bramkarze' if role == 'GK' else 'z pola') if role else ''
        y = log(target_value / start_value) if not status else None
        delta_eur = target_value - start_value if start_value is not None and target_value is not None else None
        yield dict(tm_id=pid, t=end, h=horizon, zbior=split(end), status=status or 'włączony',
                   grupa=group, mecze_sb=len(matches[pid, end]), fifa_id=fifa_id,
                   fifa_data=fifa_day, fifa_wiek_dni=fifa_age, fifa_pozycja=role,
                   tm_data_t=start_day, tm_eur_t=start_value, tm_data_h=target_day,
                   tm_eur_h=target_value, tm_wpis_w_polroczu_t=int(half_end(start_day) == end) if start_day else None,
                   tm_wpis_w_polroczu_h=int(target_day > end) if target_day else None,
                   tm_ostatni_wpis_t=raw_start_day, tm_kwota_surowa_t=raw_start,
                   tm_ostatni_wpis_h=raw_target_day, tm_kwota_surowa_h=raw_target,
                   zmiana_eur=delta_eur, y=y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sb', type=Path, default=BASE / 'Proba/statsbomb_tm.csv.gz')
    parser.add_argument('--fifa', type=Path, default=BASE / 'Proba/fifa_tm.csv.gz')
    parser.add_argument('--tm', type=Path, default=BASE / 'Transfermarkt/do_2026-06-30/wyceny.csv.gz')
    parser.add_argument('--wynik', type=Path, default=BASE / 'Proba/panel_polroczny.csv.gz')
    age = parser.add_mutually_exclusive_group()
    age.add_argument('--maks-wiek-fifa', type=int, default=365,
                     help='Maksymalny wiek oceny gry w dniach (domyślnie 365).')
    age.add_argument('--bez-limitu-wieku-fifa', dest='maks_wiek_fifa', action='store_const', const=None,
                     help='Dopuszczaj także oceny gry sprzed ponad roku.')
    args = parser.parse_args()
    matches = appearances(args.sb)
    players = {pid for pid, end in matches}
    prices, raw_prices = price_history(args.tm, players)
    data = list(panel(matches, prices, raw_prices, rating_history(args.fifa, players), args.maks_wiek_fifa))
    if not data:
        raise ValueError('Brak występów do daty granicznej')
    args.wynik.parent.mkdir(parents=True, exist_ok=True)
    partial = args.wynik.with_suffix('.part')
    with gzip.open(partial, 'wt', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    partial.replace(args.wynik)
    print('Kwalifikacja:', Counter(r['status'] for r in data))
    print('Próba:', Counter((r['zbior'], r['grupa']) for r in data if r['status'] == 'włączony'))


if __name__ == '__main__':
    main()
