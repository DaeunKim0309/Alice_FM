"""Compare an ALICE adapter's track candidates with ALICE's own TPC reconstruction on its test events.

Copied from tpc_mae/reports/alice_adapter_vs_reco_20261222/compare_reco.py; paths are arguments now and the
findable mask comes straight from the ROOT tree (mc_flag bit4) instead of a separate findable dataset.
usage: compare_reco.py OUT_DIR DATA_DIR ALICE_RAW_DIR [WORKERS]   (env with uproot; OUT_DIR holds pred.npz)
 Reads pred.npz from infer_test.py and, per test event, the ROOT branches hit_trk / hit_trk2
(ALICE reco track index per cluster; a shared cluster can carry two), trk_label (ALICE's MC label per track,
negative = ALICE calls it fake), hit_mc0, mc_label, mc_flag, mc_px/py/pz. Reco information is used only here,
for evaluation; it was never a model input.

Candidates: ALICE = reco tracks (their cluster sets); ours = predicted masks (hits with the same assignment).
For each candidate: majority MC particle (hit_mc0, unlabelled = -1) and purity = share of its hits from it.
1. ALICE-track reproduction: a reco track r counts as reproduced when one of our candidates holds > 50% of r's
   hits and that candidate's majority particle is r's majority particle (our candidate may be longer than r,
   e.g. a looper that ALICE stops after the first arc).
2. Per MC particle, found by a method if some candidate has it as majority particle with
   (A) purity > 50% and >= 10 hits of it ("label match", close to ALICE's own convention), or
   (B) purity > 50% and > 50% of the particle's hits (double majority).
   Particles found by us but not by ALICE are the "extra" tracks.
Writes tables.npz (per-particle, per-reco-track and per-predicted-candidate rows) and summary.json.
"""
import json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None     # folder with pred.npz
DATA = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None    # base dataset (tid = hit_mc0, unlabelled -> 1e6)
RAW = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None     # treeout_fm4alice_tpc_*.root
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 8
NOISE_ID = 10 ** 6
MIN_HITS_A = 10
BRANCHES = ['hit_trk', 'hit_trk2', 'hit_mc0', 'trk_label', 'trk_pt', 'trk_tpcNcls', 'mc_label', 'mc_flag', 'mc_px', 'mc_py', 'mc_pz', 'mc_pdg']


def cand_stats(hit, cand, mc):
    """hit/cand: pairs (hit index, candidate id >= 0). Returns per-candidate size, majority label, majority count,
    and the (candidate, label) -> count table as arrays."""
    lab = mc[hit]
    if len(hit) == 0:
        z = np.zeros(0, np.int64); return z, z, z, z, np.zeros((2, 0), np.int64), z
    u, cnt = np.unique(np.stack([cand, lab]), axis=1, return_counts=True)
    c_ids, inv = np.unique(u[0], return_inverse=True)
    size = np.bincount(inv, weights=cnt).astype(np.int64)
    order = np.lexsort((-cnt, inv))                       # per candidate, largest label count first
    first = order[np.r_[True, inv[order][1:] != inv[order][:-1]]]
    return c_ids, size, u[1][first], cnt[first], u, cnt


def found_tables(c_ids, size, maj, majn, part_ids, part_n):
    """For each particle: best (largest) overlap among candidates where it is the majority with purity > 50%,
    and the number of such candidates."""
    ok = majn * 2 > size
    best = defaultdict(int); ncand = defaultdict(int)
    for m, k in zip(maj[ok], majn[ok]):
        best[m] = max(best[m], k); ncand[m] += 1
    b = np.array([best.get(p, 0) for p in part_ids]); n = np.array([ncand.get(p, 0) for p in part_ids])
    return b, n


def job(args):
    import uproot
    path, entries, preds, tids, sizes = args
    with uproot.open(path) as f:
        a = f['fmTree'].arrays(BRANCHES, library='np')
    P, R, C = [], [], []
    for e, pred, tid, n0, ev_k in zip(entries, preds, tids, sizes, range(len(entries))):
        mc = a['hit_mc0'][e].astype(np.int64); n = len(mc)
        assert n == n0 and len(pred) == n
        lab = a['mc_label'][e].astype(np.int64); flag = a['mc_flag'][e]
        srt = np.argsort(lab); pos_of = lambda x: srt[np.searchsorted(lab, x, sorter=srt)]
        is_f = np.isin(mc, lab[(flag >> 4) & 1 == 1]) & (mc >= 0)
        assert np.array_equal(tid, np.where(mc < 0, NOISE_ID, mc)), 'hit order differs from the dataset'
        tid = np.where(is_f, mc, NOISE_ID)                    # findable view: hits of particles with an ALICE track
        # particles with hits
        pids, pn = np.unique(mc[mc >= 0], return_counts=True)
        pi = pos_of(pids); pf = (flag[pi] >> 4) & 1; pprim = flag[pi] & 1
        pt = np.hypot(a['mc_px'][e][pi], a['mc_py'][e][pi]); pp = np.sqrt(pt ** 2 + a['mc_pz'][e][pi] ** 2)
        # ALICE candidates (a shared cluster belongs to both of its tracks)
        t1 = a['hit_trk'][e]; t2 = a['hit_trk2'][e]; h = np.arange(n)
        rh = np.concatenate([h[t1 >= 0], h[t2 >= 0]]); rc = np.concatenate([t1[t1 >= 0], t2[t2 >= 0]]).astype(np.int64)
        r_ids, r_size, r_maj, r_majn, _, _ = cand_stats(rh, rc, mc)
        # our candidates
        ok = pred >= 0
        c_ids, c_size, c_maj, c_majn, _, _ = cand_stats(h[ok], pred[ok].astype(np.int64), mc)
        aA, aN = found_tables(r_ids, r_size, r_maj, r_majn, pids, pn)
        oA, oN = found_tables(c_ids, c_size, c_maj, c_majn, pids, pn)
        for j in range(len(pids)):
            P.append((ev_k, pids[j], pn[j], pf[j], pprim[j], pt[j], pp[j], aA[j], aN[j], oA[j], oN[j], a['mc_pdg'][e][pi[j]]))
        # 1. reproduction of each ALICE track by one of our candidates
        c_maj_of = dict(zip(c_ids.tolist(), c_maj.tolist())); c_size_of = dict(zip(c_ids.tolist(), c_size.tolist()))
        p_f = dict(zip(pids.tolist(), pf.tolist()))
        for r, s, m, k in zip(r_ids, r_size, r_maj, r_majn):
            hits = rh[rc == r]; ours = pred[hits].astype(np.int64)
            u, cnt = np.unique(ours[ours >= 0], return_counts=True)
            if len(u):
                best = u[np.argmax(cnt)]; bn = cnt.max(); bm = c_maj_of[best]; bs = c_size_of[best]
            else:
                best, bn, bm, bs = -1, 0, -2, 0
            R.append((ev_k, r, s, m, k, p_f.get(m, 0), a['trk_label'][e][r], a['trk_tpcNcls'][e][r], a['trk_pt'][e][r], best, bn, bm, bs))
        # our candidates vs ALICE tracks
        r_best = defaultdict(int)
        for m, k, s in zip(r_maj, r_majn, r_size):
            if k * 2 > s: r_best[m] = max(r_best[m], k)
        for c, s, m, k in zip(c_ids, c_size, c_maj, c_majn):
            C.append((ev_k, c, s, m, k, p_f.get(m, 0), int(m >= 0 and r_best.get(m, 0) > 0), int((tid[pred == c] == NOISE_ID).sum())))
    return P, R, C


def main():
    meta = json.loads((DATA / 'manifest.json').read_text()); prov = np.load(DATA / 'provenance.npy')
    pred = np.load(OUT / 'pred.npz'); ids = pred['ids']; off = pred['off']; assign = pred['assign']
    tid = np.load(DATA / 'tid.npy', mmap_mode='r'); doff = np.load(DATA / 'off.npy'); size = np.load(DATA / 'size.npy')
    files = meta['file_names']; groups = defaultdict(list)
    for k, i in enumerate(ids): groups[int(prov[i, 0])].append(k)
    jobs, order = [], []
    for fi, ks in groups.items():
        path = str(RAW / Path(files[fi]).name)
        jobs.append((path, [int(prov[ids[k], 1]) for k in ks], [assign[off[k]:off[k + 1]] for k in ks],
                     [np.asarray(tid[doff[ids[k]]:doff[ids[k] + 1]]) for k in ks], [int(size[ids[k]]) for k in ks]))
        order.append(ks)
    Pr, Rr, Cr = [], [], []
    with ProcessPoolExecutor(WORKERS) as ex:
        for ks, (P, R, C) in zip(order, ex.map(job, jobs)):
            Pr += [(ks[r[0]],) + r[1:] for r in P]; Rr += [(ks[r[0]],) + r[1:] for r in R]; Cr += [(ks[r[0]],) + r[1:] for r in C]
    P = np.array(Pr, dtype=float); R = np.array(Rr, dtype=float); C = np.array(Cr, dtype=float)
    np.savez(OUT / 'tables.tmp.npz', particles=P, reco=R, ours=C,
             particles_cols=np.array(['event', 'label', 'n_hits', 'findable', 'primary', 'pt', 'p', 'alice_best_hits', 'alice_n_cand', 'ours_best_hits', 'ours_n_cand', 'pdg']),
             reco_cols=np.array(['event', 'track', 'n_hits', 'maj_label', 'maj_hits', 'maj_findable', 'trk_label', 'tpcNcls', 'trk_pt', 'our_best_cand', 'our_overlap', 'our_cand_maj', 'our_cand_size']),
             ours_cols=np.array(['event', 'cand', 'n_hits', 'maj_label', 'maj_hits', 'maj_findable', 'alice_found_maj', 'nonfindable_hits']))
    (OUT / 'tables.tmp.npz').replace(OUT / 'tables.npz')
    print('rows', len(P), len(R), len(C))


if __name__ == '__main__':
    main()
