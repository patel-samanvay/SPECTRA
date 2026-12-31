import numpy as np
from sklearn import metrics as m


def counting(y, p):
    e = p - y
    a = abs(e)
    return dict(
        mae=a.mean(),
        mse=(e**2).mean(),
        rmse=np.sqrt((e**2).mean()),
        median=np.median(a),
        accuracy=(a == 0).mean(),
        within1=(a <= 1).mean(),
        within2=(a <= 2).mean(),
        over=(e > 0).mean(),
        under=(e < 0).mean(),
        bias=e.mean(),
        by_level={str(k): a[y == k].mean() for k in np.unique(y)},
    )


def rounded(p):
    return np.rint(p).clip(0, 7).astype(int)


def evaluate(y, p, reg=False):
    q = rounded(p)
    labels = np.arange(8)
    out = counting(y, q)
    if reg:
        out["continuous"] = counting(y, p)
    out.update(
        balanced=m.balanced_accuracy_score(y, q),
        precision=m.precision_score(y, q, average="macro", zero_division=0),
        recall=m.recall_score(y, q, average="macro", zero_division=0),
        macro_f1=m.f1_score(y, q, average="macro"),
        weighted_f1=m.f1_score(y, q, average="weighted"),
        class_f1=m.f1_score(y, q, labels=labels, average=None),
        kappa=m.cohen_kappa_score(y, q, weights="quadratic"),
        confusion=m.confusion_matrix(y, q, labels=labels),
        normalized=m.confusion_matrix(y, q, labels=labels, normalize="true"),
    )
    return out


def split(d, room, strategy):
    same = d["room"] == room
    primary = d["y"] < 8
    if strategy == "loro":
        tr = primary & ~same
        te = primary & same
    else:
        tr, te = np.zeros((2, len(same)), bool)
        for k in np.unique(d["key"][same & primary]):
            sel = d["key"] == k
            cut = d["end"][sel].max() * 0.7
            tr |= sel & (d["end"] < cut - 2)
            te |= sel & (d["start"] >= cut + 2)
    verify(d, tr, te, room, strategy)
    return tr, te


def verify(d, tr, te, room, strategy):
    assert tr.any() and te.any() and not (tr & te).any()
    assert (d["room"][te] == room).all() and d["y"][tr | te].max() < 8
    assert len(np.unique(d["id"][tr | te])) == sum(tr | te)
    if strategy == "loro":
        assert not (d["room"][tr] == room).any()
    for k in set(d["key"][tr]) & set(d["key"][te]):
        a = tr & (d["key"] == k)
        b = te & (d["key"] == k)
        assert (
            d["j"][a].max() <= d["i"][b].min()
            and d["end"][a].max() + 4 <= d["start"][b].min()
        )
