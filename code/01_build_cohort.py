"""Step 1 - read every official capture-file CSV, audit it, and draw the class-capped analytic cohort."""
import os, sys, json, time, glob
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import *

def list_files():
    out = []
    for c in CLASSES:
        fs = sorted(glob.glob(os.path.join(DATA_DIR, c, "*.csv")))
        out += [(c, f) for f in fs]
    return out

def work(args):
    fid, cls, path = args
    df = pd.read_csv(path)
    assert list(df.columns) == FEATURES, (path, list(df.columns))
    X = df.to_numpy(dtype=np.float64)
    n = len(X)
    cap = BENIGN_CAP if cls == "Benign_Final" else ATTACK_CAP
    rng = np.random.default_rng([20231, fid])
    key = rng.random(n)
    keep = np.argsort(key, kind="stable")[:cap]
    keep.sort()
    info = dict(fid=fid, cls=cls, file=os.path.basename(path), n=n,
                n_nan=int(np.isnan(X).sum()), n_inf=int(np.isinf(X).sum()),
                rows_nonfinite=int((~np.isfinite(X)).any(1).sum()),
                n_dup_within=int(df.duplicated().sum()),
                nan_per_col=np.isnan(X).sum(0).tolist(), inf_per_col=np.isinf(X).sum(0).tolist())
    with np.errstate(all="ignore"):
        Xf = np.where(np.isfinite(X), X, np.nan)
        info["cmin"] = np.nanmin(Xf, 0).tolist(); info["cmax"] = np.nanmax(Xf, 0).tolist()
    block = (keep * N_BLOCKS // n).astype(np.int16)
    return info, X[keep], key[keep], keep.astype(np.int64), block

if __name__ == "__main__":
    t0 = time.time()
    files = list_files()
    print(len(files), "files")
    jobs = [(i, c, f) for i, (c, f) in enumerate(files)]
    infos, Xs, keys, rows, blocks, fids = [], [], [], [], [], []
    with Pool(10) as pool:
        for k, (info, X, key, row, block) in enumerate(pool.imap(work, jobs, chunksize=1)):
            infos.append(info); Xs.append(X); keys.append(key); rows.append(row); blocks.append(block)
            fids.append(np.full(len(X), info["fid"], np.int32))
            if k % 40 == 0: print(k, info["file"], info["n"], round(time.time() - t0), flush=True)
    finfo = pd.DataFrame(infos)
    X = np.concatenate(Xs); key = np.concatenate(keys); row = np.concatenate(rows)
    block = np.concatenate(blocks); fid = np.concatenate(fids)
    del Xs
    cls_of_fid = finfo.set_index("fid")["cls"]
    cls = cls_of_fid.loc[fid].to_numpy()
    keep = np.zeros(len(X), bool)
    for c in CLASSES:
        idx = np.flatnonzero(cls == c)
        cap = BENIGN_CAP if c == "Benign_Final" else ATTACK_CAP
        sel = idx[np.argsort(key[idx], kind="stable")[:cap]]
        keep[sel] = True
    X, row, block, fid, cls = X[keep], row[keep], block[keep], fid[keep], cls[keep]
    cid = np.array([CLASSES.index(c) for c in cls], np.int16)
    np.save(os.path.join(CACHE, "X_raw.npy"), X)
    np.savez(os.path.join(CACHE, "meta.npz"), row=row, block=block, fid=fid, cid=cid)
    finfo.to_pickle(os.path.join(CACHE, "file_info.pkl"))
    tot = finfo.groupby("cls").agg(files=("n", "size"), records=("n", "sum"), nonfinite=("rows_nonfinite", "sum"),
                                   dup_within=("n_dup_within", "sum"))
    tot["sampled"] = pd.Series(cls).value_counts()
    tot["family"] = [FAMILY_OF[c] for c in tot.index]
    print(tot.to_string())
    print("TOTAL records", finfo.n.sum(), "cohort", len(X), "time", round(time.time() - t0))
    tot.to_csv(os.path.join(CACHE, "class_totals.csv"))
