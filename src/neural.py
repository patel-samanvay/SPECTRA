"""Sequence models, inner room validation and refit checkpoints."""

import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
DEVICE = "cuda" if torch.cuda.is_available() and not os.getenv("SPECTRA_CPU") else "cpu"
torch.backends.cudnn.benchmark = False
# Preserve CPU-trained recurrent decision boundaries on Ampere and newer GPUs.
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True, warn_only=True)


def encoder(n):
    return nn.Sequential(
        nn.Conv1d(n, 24, 5, padding=2),
        nn.GELU(),
        nn.MaxPool1d(2),
        nn.Conv1d(24, 32, 3, padding=1),
        nn.GELU(),
    )


class TemporalBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.pad = 2 * d
        self.conv = nn.Conv1d(32, 32, 3, dilation=d)

    def forward(self, x):
        return x + F.gelu(self.conv(F.pad(x, (self.pad, 0))))


class Network(nn.Module):
    def __init__(self, alg, n):
        super().__init__()
        self.alg = alg
        if alg == "MLP":
            self.body = nn.Sequential(
                nn.Linear(2 * n, 48), nn.ReLU(), nn.Linear(48, 32), nn.ReLU()
            )
        if alg == "Dual":
            self.left = encoder(4)
            self.right = encoder(n - 4)
        if alg in ("CNN", "CNN-LSTM"):
            self.body = encoder(n)
        if alg in ("GRU", "LSTM", "CNN-LSTM"):
            self.rnn = (nn.GRU if alg == "GRU" else nn.LSTM)(
                32 if alg == "CNN-LSTM" else n, 32, batch_first=True
            )
        if alg == "TCN":
            self.body = nn.Sequential(
                nn.Conv1d(n, 32, 1), *[TemporalBlock(d) for d in (1, 2, 4, 8)]
            )
        if alg == "Transformer":
            self.embed = nn.Linear(n, 32)
            self.pos = nn.Parameter(torch.randn(1, 48, 32) * 0.02)
            self.body = nn.TransformerEncoderLayer(32, 4, 64, 0.15, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(64 if alg == "Dual" else 32, 8)
        )

    def forward(self, x):
        alg = self.alg
        v = x.transpose(1, 2)
        if alg == "MLP":
            h = self.body(torch.cat([x.mean(1), x.std(1)], 1))
        elif alg == "Dual":
            h = torch.cat(
                [self.left(v[:, :4]).mean(2), self.right(v[:, 4:]).mean(2)], 1
            )
        elif alg in ("CNN", "TCN"):
            h = self.body(v).mean(2)
        elif alg == "Transformer":
            h = self.body(self.embed(x) + self.pos).mean(1)
        else:
            if alg == "CNN-LSTM":
                x = self.body(v).transpose(1, 2)
            h = self.rnn(x)[0].mean(1)
        return self.head(h)


def atomic(obj, path):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


class Predictor:
    def __init__(self, bundle):
        self.net = Network(bundle["alg"], bundle["n"]).to(DEVICE)
        self.net.load_state_dict(bundle["state"])
        self.net.eval()
        self.mu, self.sd = bundle["mu"].to(DEVICE), bundle["sd"].to(DEVICE)

    @torch.no_grad()
    def infer(self, x):
        x = torch.as_tensor(np.ascontiguousarray(x), device=DEVICE)
        p = (
            torch.cat(
                [self.net((b - self.mu) / self.sd).softmax(1) for b in x.split(128)]
            )
            .cpu()
            .numpy()
        )
        return p.argmax(1), p


def restore(path):
    return Predictor(torch.load(path, map_location="cpu", weights_only=True))


def stage(X, y, mask, c, path, epochs, validation):
    seed = c["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    n = X.shape[-1]
    model = Network(c["algorithm"], n).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c["epochs"])
    x = torch.tensor(X[mask], device=DEVICE)
    labels = torch.tensor(y[mask], dtype=torch.long, device=DEVICE)
    mu, sd = x.mean((0, 1)), x.std((0, 1)).clamp_min(0.0001)
    x = (x - mu) / sd
    if validation:
        val = (torch.tensor(X[~mask], device=DEVICE) - mu) / sd
        vy = torch.tensor(y[~mask], device=DEVICE, dtype=torch.long)
    history = []
    best = float("inf")
    chosen = 0
    ckpt = path.with_suffix(".resume")
    if ckpt.exists():
        saved = torch.load(ckpt, map_location=DEVICE, weights_only=True)
        model.load_state_dict(saved["state"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        history, best, chosen = saved["history"], saved["best"], saved["chosen"]
    for epoch in range(len(history), epochs):
        if validation and epoch - chosen >= 4:
            break
        model.train()
        torch.manual_seed(seed + epoch)
        loss_sum = torch.zeros((), device=DEVICE)
        for idx in torch.randperm(len(x), device=DEVICE).split(c["batch"]):
            opt.zero_grad()
            loss = F.cross_entropy(model(x[idx]), labels[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += loss.detach() * len(idx)
        sched.step()
        row = dict(epoch=epoch + 1, loss=float(loss_sum / len(x)))
        model.eval()
        if validation:
            with torch.no_grad():
                logits = torch.cat([model(b) for b in val.split(128)])
                row.update(
                    val_loss=float(F.cross_entropy(logits, vy)),
                    val_mae=float((logits.argmax(1) - vy).abs().float().mean()),
                )
        history.append(row)
        if not validation or row["val_loss"] < best:
            best = row.get("val_loss", row["loss"])
            chosen = epoch + 1
            atomic(
                dict(alg=c["algorithm"], n=n, state=model.state_dict(), mu=mu, sd=sd),
                path,
            )
        atomic(
            dict(
                history=history,
                state=model.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                chosen=chosen,
                best=best,
            ),
            ckpt,
        )
        print(path.stem, row, flush=True)
    return chosen, history


def train_net(X, y, rooms, c, path):
    if len(set(rooms)) < 2:
        raise ValueError("Neural validation requires two training rooms")
    directory = Path("experiments/checkpoints")
    directory.mkdir(parents=True, exist_ok=True)
    val_room = sorted(set(rooms))[-1]
    inner = directory / (path.stem + "-inner.pt")
    refit = directory / (path.stem + "-refit.pt")
    chosen, history = stage(X, y, rooms != val_room, c, inner, c["epochs"], True)
    reverse = []
    if c["profile"] == "full" or c.get("reverse", False):
        opposite = directory / (path.stem + "-reverse.pt")
        k, reverse = stage(X, y, rooms == val_room, c, opposite, c["epochs"], True)
        chosen = (chosen + k + 1) // 2
        opposite.with_suffix(".resume").unlink(missing_ok=True)
    _, train = stage(X, y, np.ones(len(y), bool), c, refit, chosen, False)
    bundle = torch.load(refit, weights_only=True, map_location="cpu")
    predictor = Predictor(bundle)
    atomic(dict(bundle, state=predictor.net.cpu().state_dict()), path)
    predictor.net.to(DEVICE)
    for f in [inner, refit]:
        f.with_suffix(".resume").unlink(missing_ok=True)
    return predictor, dict(
        parameters=sum(p.numel() for p in predictor.net.parameters()),
        validation_room=str(val_room),
        epochs=chosen,
        history=history,
        reverse=reverse,
        refit=train,
        device=DEVICE,
    )
