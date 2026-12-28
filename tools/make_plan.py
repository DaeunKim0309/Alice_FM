"""Build the event plan of the full ALICE dataset (run once on the original machine; the result is in plan/).

The plan fixes, for every event of the dataset, its ROOT file (file_index into file_names), entry, hit count and
split, so that
prepare_data.py rebuilds exactly the same dataset on any machine from the raw ROOT files.

Rules (same as tpc_mae/prepare_alice.py extract + extend, which built the 70k and 230k datasets):
- The 230k dataset (h_th_230k_20261222) keeps its events, their order and their indices 0..229999, so earlier
  runs and test ids stay valid. Its files are never used again (also the unused rest of partly used files).
- New events come from the never-used files, taken in the same seeded file order (seed 20261219), filling
  pretrain_val, adapter_val, test, adapter_train (in this order) up to the target sizes; whole files only, the
  last file of a split may be used in part and its rest is dropped, so no file feeds two splits. Every
  remaining eligible event goes to pretrain.
- Eligible: >= 64 hits; adapter_train / adapter_val / test events also need >= 1 MC-labelled hit.
- Within a split the old events come first, then the new ones, so the first 48k pretrain events are the 48k
  of the first M3 run, the first 192k those of the M4 run, the first 32k adapter events those of both adapters.

usage: make_plan.py ALICE_RAW_DIR SOURCE_230K_DATASET OUT_DIR   (env with uproot)
"""
import glob, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

SEED = 20261219
MIN_HITS = 64
LABELLED = {'adapter_train', 'adapter_val', 'test'}
SPLITS = ['pretrain_val', 'adapter_val', 'test', 'adapter_train', 'pretrain']
TARGET = {'pretrain_val': 5_000, 'adapter_val': 5_000, 'test': 20_000, 'adapter_train': 256_000}   # pretrain: the rest


def scan(path):
    import uproot
    with uproot.open(path) as f:
        mc = f['fmTree']['hit_mc0'].array(library='np')
    return np.array([len(m) for m in mc], np.int64), np.array([(m >= 0).sum() for m in mc], np.int64)


def main():
    raw, src, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    t0 = time.time()
    files = sorted(glob.glob(str(raw / 'treeout_fm4alice_tpc_*.root')))
    meta0 = json.loads((src / 'manifest.json').read_text())
    names = [Path(f).name for f in files]
    assert names == meta0['file_names'], 'raw file list differs from the one the 230k dataset was built from'
    prov0 = np.load(src / 'provenance.npy'); size0 = np.load(src / 'size.npy')
    with np.load(src / 'splits.npz') as z:
        ids0 = {k: z[k].copy() for k in z.files}
    E0 = len(size0)
    used = set(prov0[:, 0].tolist())
    order = [int(i) for i in np.random.default_rng(SEED).permutation(len(files)) if int(i) not in used]
    with ProcessPoolExecutor(24) as ex:
        scanned = dict(zip(order, ex.map(scan, [files[i] for i in order], chunksize=4)))
    print(f'scanned {len(order)} unused files in {time.time() - t0:.0f} s', flush=True)
    want = {k: TARGET[k] - len(ids0[k]) for k in TARGET}
    sel = {k: [] for k in SPLITS}; fpos = 0
    for split in SPLITS:
        while fpos < len(order) and (split == 'pretrain' or len(sel[split]) < want[split]):
            fi = order[fpos]; fpos += 1
            n, lab = scanned[fi]
            good = (n >= MIN_HITS) & ((lab > 0) if split in LABELLED else True)
            take = np.flatnonzero(good)
            if split != 'pretrain':
                take = take[:want[split] - len(sel[split])]
            sel[split] += [(fi, int(e), int(n[e])) for e in take]
        if split != 'pretrain':
            assert len(sel[split]) == want[split], (split, len(sel[split]), want[split])
    rows = [r for s in SPLITS for r in sel[s]]
    file = np.concatenate([prov0[:, 0], [r[0] for r in rows]]).astype(np.int32)
    entry = np.concatenate([prov0[:, 1], [r[1] for r in rows]]).astype(np.int32)
    nhits = np.concatenate([size0, [r[2] for r in rows]]).astype(np.int64)
    ids, k = {}, E0
    for s in SPLITS:
        ids[s] = np.concatenate([ids0[s], np.arange(k, k + len(sel[s]))]).astype(np.int64); k += len(sel[s])
    assert k == len(file) and len(np.unique(np.concatenate(list(ids.values())))) == len(file)
    fu = {s: set(file[v].tolist()) for s, v in ids.items()}
    for a in SPLITS:
        for b in SPLITS:
            if a < b: assert not fu[a] & fu[b], (a, b)
    assert len(set(zip(file.tolist(), entry.tolist()))) == len(file), 'an event appears twice'
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'split_plan.npz', file_index=file, entry=entry, nhits=nhits, **{f'split_{s}': v for s, v in ids.items()})
    meta = dict(
        description='Full ALICE TPC dataset plan: ROOT file, entry, hit count and split of every event, in dataset order.',
        raw_files=len(files), events_in_unused_files=int(sum(len(scanned[i][0]) for i in order)),
        seed=SEED, min_hits=MIN_HITS, labelled_splits=sorted(LABELLED), split_order=SPLITS,
        counts={s: int(len(v)) for s, v in ids.items()}, files_per_split={s: len(v) for s, v in fu.items()},
        points=int(nhits.sum()), points_per_split={s: int(nhits[v].sum()) for s, v in ids.items()},
        files_unused=len(order) - fpos, events=int(len(file)),
        source_230k=dict(path=src.name, events=E0, note='indices 0..229999 are the 230k dataset, same order'),
        estats=meta0['estats'], estats_note='mean/std of log(hit_q) over the first 48k pretrain events; kept for every encoder',
        charge_fix='hit_q <= 0 is set to 6.0 (as in the 70k/230k datasets)',
        columns=['hit_q', 'hit_x', 'hit_y', 'hit_z'], file_names=names, built_seconds=time.time() - t0)
    (out / 'split_plan.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != 'file_names'}, indent=1))


if __name__ == '__main__':
    main()
