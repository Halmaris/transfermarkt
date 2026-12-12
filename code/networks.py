"""Encode tabular attributes and the optional match and readership sequences."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from study_files import input_file

# Predict six-month log valuation changes with tabular and match-sequence networks.


def zaproponuj(metoda, trial):
    """Use the same tuning ranges across roles and source sets."""
    if metoda not in ('mlp', 'mlp_gru'):
        raise ValueError(f'Nieznana architektura: {metoda}')
    p = {
        'width': trial.suggest_categorical('width', [32, 64]),
        'embedding_dim': trial.suggest_categorical('embedding_dim', [4, 8]),
        'dropout': trial.suggest_float('dropout', 0., 0.25),
        'lr': trial.suggest_float('lr', 0.0005, 0.003, log=True),
        'epochs': trial.suggest_categorical('epochs', [8, 12, 16]),
    }
    if metoda == 'mlp_gru':
        p['gru_hidden'] = trial.suggest_categorical('gru_hidden', [16, 32])
    return p


def _liczbowe(train, other):
    """Standardize on training data and flag missing values."""
    a = train.to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
    b = other.to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
    if np.isinf(a).any() or np.isinf(b).any():
        raise ValueError('Nieskończona wartość predyktora.')
    missing_a, missing_b = np.isnan(a), np.isnan(b)
    n = np.maximum((~missing_a).sum(axis=0), 1)
    mean = (np.nansum(a, axis=0, dtype=np.float64) / n).astype(np.float32)
    a -= mean
    b -= mean
    a[missing_a] = 0
    b[missing_b] = 0
    sd = np.sqrt(np.einsum('ij,ij->j', a, a, dtype=np.float64) / n).astype(np.float32)
    # Constant or wholly missing training fields have no estimable effect.
    constant = sd == 0
    sd[constant] = 1
    a[:, constant] = 0
    b[:, constant] = 0
    mask = missing_a.any(axis=0) & ~missing_a.all(axis=0)
    def tensor(data, missing):
        data /= sd
        return torch.from_numpy(np.concatenate([data, missing[:, mask]], axis=1))
    return tensor(a, missing_a), tensor(b, missing_b)


def _tabela(x, other):
    """Reserve code 0 for unseen levels and 1 for observed missing values."""
    if not x.columns.equals(other.columns) or x.columns.has_duplicates:
        raise ValueError('Różne lub powtórzone kolumny cech.')
    forbidden = {'y', 't', 'h', 'match_date', 'tm_id', 'match_id', 'fifa_id', 'sb_player_id', 'tm_eur_h'}
    if forbidden.intersection(x.columns):
        raise ValueError('Identyfikator, data lub wynik w macierzy predyktorów.')
    nums = x.select_dtypes(include='number').columns
    a, b = _liczbowe(x[nums], other[nums])
    cats = [col for col in x if col not in nums]
    ca = np.zeros((len(x), len(cats)), dtype=np.int64)
    cb = np.zeros((len(other), len(cats)), dtype=np.int64)
    sizes = []
    for j, col in enumerate(cats):
        levels = pd.Index(x[col].dropna().unique())
        for series, dest in [(x[col], ca), (other[col], cb)]:
            idx = levels.get_indexer(series)
            dest[:, j] = np.where(idx < 0, 0, idx + 2)
            if x[col].isna().any():
                dest[series.isna().to_numpy(), j] = 1
        sizes.append(len(levels) + 2)
    return (a, torch.from_numpy(ca)), (b, torch.from_numpy(cb)), sizes


def _mecze(seq, index):
    """Order each player’s matches by date and omit identifiers from network inputs."""
    if seq is None or list(seq.index.names) != ['tm_id', 't'] or list(index.names) != ['tm_id', 't']:
        raise ValueError('Sekwencja wymaga indeksu zawodnik–data.')
    row = index.get_indexer(seq.index)
    if (row < 0).any() or len(np.unique(row)) != len(index):
        raise ValueError('Sekwencje i macierz X muszą obejmować te same obserwacje.')
    dates = pd.to_datetime(seq['match_date'], errors='raise').to_numpy(dtype='datetime64[D]')
    origins = pd.to_datetime(index.get_level_values('t'), errors='raise').to_numpy(dtype='datetime64[D]')[row]
    half = lambda days: days.astype('datetime64[M]').astype('int64') // 6
    if np.isnat(dates).any() or np.isnat(origins).any() or (dates > origins).any() or (half(dates) != half(origins)).any():
        raise ValueError('Brak daty lub mecz spoza półrocza kończącego się w punkcie prognozy.')
    ids = seq['match_id']
    if ids.isna().any() or pd.DataFrame({'row': row, 'id': ids.to_numpy()}).duplicated().any():
        raise ValueError('Brak identyfikatora lub powtórzony mecz zawodnika.')
    ordered = np.lexsort((ids.to_numpy(), dates, row))
    fields = seq.drop(columns=['match_date', 'match_id'])
    if any(not c.startswith('sb_') or c.endswith('_id') for c in fields):
        raise ValueError('Każde pole meczowe musi być cechą StatsBomb.')
    counts = np.bincount(row, minlength=len(index))
    starts = np.cumsum(counts) - counts
    return fields.iloc[ordered], torch.from_numpy(starts), torch.from_numpy(counts)


class _Siec(nn.Module):
    def __init__(self, n_num, sizes, n_match, p):
        super().__init__()
        dims = [min(p['embedding_dim'], max(2, int(np.ceil(np.sqrt(n))))) for n in sizes]
        self.emb = nn.ModuleList(nn.Embedding(n, d, padding_idx=0) for n, d in zip(sizes, dims))
        width = p['width']
        self.tab = nn.Sequential(nn.Linear(max(n_num + sum(dims), 1), width), nn.ReLU(),
                                 nn.Dropout(p['dropout']), nn.Linear(width, width), nn.ReLU())
        self.gru = nn.GRU(n_match, p['gru_hidden'], batch_first=True) if n_match else None
        fused_width = width + (p['gru_hidden'] if self.gru is not None else 0)
        self.output = nn.Sequential(nn.Linear(fused_width, width // 2), nn.ReLU(),
                                    nn.Dropout(p['dropout']), nn.Linear(width // 2, 1))

    def forward(self, tab, matches, idx):
        numbers, categories = tab
        values = [numbers[idx]] + [layer(categories[idx, j]) for j, layer in enumerate(self.emb)]
        tabular = torch.cat(values, dim=1)
        if tabular.shape[1] == 0:
            tabular = tabular.new_zeros(len(idx), 1)
        representation = self.tab(tabular)
        if self.gru is not None:
            flat, start, count = matches
            lengths = count[idx]
            step = torch.arange(lengths.max())
            padding = step.unsqueeze(0) >= lengths.unsqueeze(1)
            offsets = start[idx].unsqueeze(1) + step.unsqueeze(0)
            offsets.masked_fill_(padding, 0)
            seq = flat[offsets].masked_fill_(padding.unsqueeze(-1), 0)
            states, _ = self.gru(seq)
            # Read the last observed match state before padding.
            last = states[torch.arange(len(idx)), lengths - 1]
            representation = torch.cat([representation, last], dim=1)
        return self.output(representation).squeeze(1)


def dopasuj(metoda, parametry, x, y, x_eval, *, seed, mecze=None, mecze_eval=None):
    """Fit on the training rows and preserve the evaluation order."""
    if metoda not in ('mlp', 'mlp_gru'):
        raise ValueError(f'Nieznana architektura: {metoda}')
    if (not len(x) or not len(x_eval) or len(y) != len(x) or
            not x.index.is_unique or not x_eval.index.is_unique):
        raise ValueError('Pusty zbiór, różna liczba etykiet lub powtórzone klucze obserwacji.')
    if isinstance(y, pd.Series) and not y.index.equals(x.index):
        raise ValueError('Indeksy X i y mają różną kolejność.')
    target = torch.tensor(np.asarray(y, dtype=np.float32))
    if target.ndim != 1 or not torch.isfinite(target).all():
        raise ValueError('Oczekiwano wektora skończonych zmian logarytmicznych.')
    train, test, sizes = _tabela(x, x_eval)
    seq_train = seq_test = None
    n_match = 0
    if metoda == 'mlp_gru':
        a, a0, n_a = _mecze(mecze, x.index)
        b, b0, n_b = _mecze(mecze_eval, x_eval.index)
        if not len(a.columns) or not a.columns.equals(b.columns):
            raise ValueError('Różne lub puste zestawy pól meczowych.')
        train_match, eval_match = _liczbowe(a, b)
        seq_train, seq_test = (train_match, a0, n_a), (eval_match, b0, n_b)
        n_match = train_match.shape[1]
    batch = 256
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(threads, 2))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = _Siec(train[0].shape[1], sizes, n_match, parametry)
            optimizer = torch.optim.AdamW(model.parameters(), lr=parametry['lr'])
            for _ in range(parametry['epochs']):
                for idx in torch.randperm(len(target)).split(batch):
                    pred = model(train, seq_train, idx)
                    loss = nn.functional.l1_loss(pred, target[idx])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
            model.eval()
            with torch.no_grad():
                forecasts = [model(test, seq_test, idx) for idx in torch.arange(len(x_eval)).split(batch)]
                out = torch.cat(forecasts).numpy()
    finally:
        torch.set_num_threads(threads)
    if not np.isfinite(out).all():
        raise ValueError('Nieskończone prognozy sieci.')
    return out


# Encode the daily readership series alongside tabular and optional match inputs.


def parametry(trial, matches):
    p = zaproponuj('mlp_gru' if matches else 'mlp', trial)
    p['views_hidden'] = trial.suggest_categorical('views_hidden', [8, 16, 32])
    return p


def wczytaj_dni(path, index):
    """Align the 112 daily observations to each model row."""
    with np.load(input_file(path), allow_pickle=False) as f:
        ids, origins, views = (f[c] for c in ('tm_id', 't', 'views'))
    if ids.dtype != np.int64 or origins.dtype.kind != 'U' or ids.ndim != 1 or origins.shape != ids.shape:
        raise ValueError(f'Nieprawidłowe klucze NPZ: {path}')
    if views.dtype != np.float32 or views.shape != (len(ids), 112) or np.isinf(views).any() or (views < 0).any():
        raise ValueError(f'Oczekiwano 112 nieujemnych odsłon lub NaN: {path}')
    labelled = pd.MultiIndex.from_arrays([ids,origins], names=['tm_id','t'])
    if not labelled.is_unique or not index.is_unique or len(labelled) != len(index):
        raise ValueError(f'Nieunikalne lub niepełne klucze odsłon: {path}')
    order = labelled.get_indexer(index)
    if (order < 0).any():
        raise ValueError(f'Inny zestaw kluczy zawodnik–data: {path}')
    return views[order]


def dni(a, b):
    """Scale log readership on training data and retain its observation mask."""
    observed = np.isfinite(a)
    n = int(observed.sum())
    samples = np.log1p(a[observed].astype('float64'))
    mean, sd = (samples.mean(), samples.std()) if n else (0., 0.)

    def encode(x):
        mask = np.isfinite(x) if n else np.zeros_like(x, dtype=bool)
        values = np.zeros_like(x)
        if sd > 1e-7:
            values[mask] = (np.log1p(x[mask].astype('float64')) - mean) / sd
        # Set the GRU output to zero for entirely missing series.
        return torch.from_numpy(np.stack([values, mask.astype('float32')], axis=2)), torch.from_numpy(mask.any(axis=1))

    return encode(a), encode(b)


@dataclass
class Dane:
    tab: tuple
    mecze: tuple | None
    dni: tuple


def przygotuj(x, xv, obs, obsv, seq=None, seqv=None):
    if ((seq is None) != (seqv is None) or len(obs) != len(x) or len(obsv) != len(xv)
            or not x.index.is_unique or not xv.index.is_unique):
        raise ValueError('Niezgodne wejścia gałęzi sieci')
    train, val, sizes = _tabela(x, xv)
    daily, daily_val = dni(obs, obsv)
    match = match_val = None
    if seq is not None:
        a, start, n = _mecze(seq, x.index)
        b, startv, nv = _mecze(seqv, xv.index)
        if not len(a.columns) or not a.columns.equals(b.columns):
            raise ValueError('Niezgodne kolumny zdarzeń między zbiorami')
        aa, bb = _liczbowe(a, b)
        match, match_val = (aa, start, n), (bb, startv, nv)
    return Dane(train,match,daily), Dane(val,match_val,daily_val), sizes


class SiecOdslon(nn.Module):
    def __init__(self, train, sizes, p):
        super().__init__()
        n_match = 0 if train.mecze is None else train.mecze[0].shape[1]
        # Reuse the tabular and optional match representation before the regression head.
        self.tab_mecze = _Siec(train.tab[0].shape[1], sizes, n_match, p)
        self.tab_mecze.output = nn.Identity()
        self.odslony = nn.GRU(2, p['views_hidden'], batch_first=True)
        width = p['width'] + (p['gru_hidden'] if n_match else 0) + p['views_hidden'] + 1
        self.wynik = nn.Sequential(nn.Linear(width,p['width']//2), nn.ReLU(), nn.Dropout(p['dropout']), nn.Linear(p['width']//2,1))

    def forward(self, rows, idx):
        z = self.tab_mecze(rows.tab, rows.mecze, idx)
        sequence, exists = rows.dni
        available = exists[idx]
        state = z.new_zeros(len(idx), self.odslony.hidden_size)
        if available.any():
            _, h = self.odslony(sequence[idx[available]])
            state[available] = h[0]
        return self.wynik(torch.cat([z,state,available[:,None].to(z.dtype)],dim=1)).squeeze(1)


def fit_readership(train, target, val, sizes, p, seed):
    y = torch.as_tensor(np.asarray(target,dtype='float32'))
    if y.shape != (len(train.tab[0]),) or not torch.isfinite(y).all() or not len(val.tab[0]):
        raise ValueError('Brak lub nieprawidłowe etykiety')
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(2, threads))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            fit = SiecOdslon(train,sizes,p)
            opt = torch.optim.AdamW(fit.parameters(),lr=p['lr'])
            for _ in range(p['epochs']):
                for idx in torch.randperm(len(y)).split(256):
                    loss = nn.functional.l1_loss(fit(train,idx),y[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            fit.eval()
            with torch.no_grad():
                pred = torch.cat([fit(val,idx) for idx in torch.arange(len(val.tab[0])).split(256)]).numpy()
    finally:
        torch.set_num_threads(threads)
    if not np.isfinite(pred).all():
        raise ValueError('Nieskończona prognoza')
    return pred
