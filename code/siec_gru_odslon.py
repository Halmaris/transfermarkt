"""Encode the daily readership series alongside tabular and optional match inputs."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from siec_wyceny import _Siec, _liczbowe, _mecze, _tabela, zaproponuj


def parametry(trial, matches):
    p = zaproponuj('mlp_gru' if matches else 'mlp', trial)
    p['views_hidden'] = trial.suggest_categorical('views_hidden', [8, 16, 32])
    return p


def wczytaj_dni(path, index):
    """Align the 112 daily observations to each model row."""
    with np.load(path, allow_pickle=False) as f:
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


def dopasuj(train, target, val, sizes, p, seed):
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
