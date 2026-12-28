"""Summary numbers of the adapter-vs-ALICE-reco comparison from tables.npz (any env with numpy). Writes summary.json.
Copied from tpc_mae/reports/alice_adapter_vs_reco_20261222/summarize.py; the event count comes from pred.npz and
the core MC-based numbers of the 2026-12-23 report (primary pT > 0.5 GeV by hit count, purity > 0.9) are added.
usage: summarize.py OUT_DIR"""
import json, sys
from pathlib import Path
import numpy as np

OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent   # folder with pred.npz
z = np.load(OUT / 'tables.npz')
T = lambda n: {c: z[n][:, i] for i, c in enumerate(z[n + '_cols'])}
P, R, C = T('particles'), T('reco'), T('ours')
with np.load(OUT / 'pred.npz') as _p: E = len(_p['ids'])
f = P['findable'] == 1; nf = ~f
A = P['alice_best_hits'] >= 10; O = P['ours_best_hits'] >= 10                      # label match: purity > 50%, >= 10 hits
Ad = P['alice_best_hits'] * 2 > P['n_hits']; Od = P['ours_best_hits'] * 2 > P['n_hits']   # double majority
pur = R['maj_hits'] / R['n_hits']; frac = R['our_overlap'] / R['n_hits']
rep = (frac > .5) & (R['our_cand_maj'] == R['maj_label']); good = (pur > .5) & (R['trk_label'] >= 0)
key = R['event'] * 1e7 + R['maj_label']; o = np.lexsort((-R['n_hits'], key))
first = np.zeros(len(key), bool); first[o[np.r_[True, key[o][1:] != key[o][:-1]]]] = True
bgc = {(e, c): b for e, c, b in zip(C['event'], C['cand'], C['nonfindable_hits'] * 2 > C['n_hits'])}
miss = good & ~rep
miss_bg = np.array([bgc[(e, c)] for e, c in zip(R['event'][miss], R['our_best_cand'][miss])])
ev = P['event'].astype(int); nF = np.bincount(ev[f], minlength=E); nC = np.bincount(C['event'].astype(int), minlength=E)
s = {
    'events': E,
    'alice_tracks': int(len(R['event'])), 'alice_tracks_per_event': len(R['event']) / E,
    'alice_tracks_flagged_fake': float((R['trk_label'] < 0).mean()),
    'alice_tracks_extra_pieces_of_same_particle': float((~first).mean()),
    'alice_particles': int(f.sum()), 'alice_particles_per_event': f.sum() / E,
    'reproduced_alice_tracks': float(rep[good].mean()), 'reproduced_alice_tracks_n': int(rep[good].sum()), 'alice_good_tracks_n': int(good.sum()),
    'reproduced_longest_track_per_particle': float(rep[good & first].mean()), 'reproduced_extra_pieces': float(rep[good & ~first].mean()),
    'median_share_of_alice_track_hits_in_our_cluster': float(np.median(frac[good])),
    'not_reproduced_per_event': miss.sum() / E, 'not_reproduced_into_noise_like_cluster': float(miss_bg.mean()),
    'label_match': {'alice': float(A[f].mean()), 'ours': float(O[f].mean()), 'ours_missed_per_event': (f & ~O).sum() / E},
    'double_majority': {'alice': float(Ad[f].mean()), 'ours': float(Od[f].mean()),
                        'ours_only_per_event': (f & Od & ~Ad).sum() / E, 'alice_only_per_event': (f & Ad & ~Od).sum() / E},
    'by_pt': {}, 'by_multiplicity': {},
    'non_alice_particles_ge17_hits_per_event': (nf & (P['n_hits'] >= 17)).sum() / E,
    'non_alice_particles_ge17_hits_share_of_all_hits': float(P['n_hits'][nf & (P['n_hits'] >= 17)].sum() / P['n_hits'].sum()),
    'non_alice_ge17_electron_share': float((np.abs(P['pdg'][nf & (P['n_hits'] >= 17)]) == 11).mean()),
    'non_alice_ge17_median_p_gev': float(np.median(P['p'][nf & (P['n_hits'] >= 17)])),
    'extra_tracks_per_event_label_match': (nf & O).sum() / E, 'extra_tracks_per_event_double_majority': (nf & O & Od).sum() / E,
    'extra_median_hits': float(np.median(P['n_hits'][nf & O])), 'extra_median_pt_gev': float(np.median(P['pt'][nf & O])),
    'extra_species': {k: int((np.abs(P['pdg'][nf & O]) == v).sum()) for k, v in dict(e=11, pi=211, mu=13, p=2212, K=321, d=1000010020).items()},
    'our_clusters_per_event': len(C['event']) / E,
    'our_track_like_clusters_per_event': float((C['nonfindable_hits'] * 2 <= C['n_hits']).sum() / E),
    'our_track_like_purity_gt_half': float((C['maj_hits'] * 2 > C['n_hits'])[C['nonfindable_hits'] * 2 <= C['n_hits']].mean()),
    'our_noise_like_clusters_per_event': float((C['nonfindable_hits'] * 2 > C['n_hits']).sum() / E),
}
for lo, hi in [(0, .1), (.1, .2), (.2, .5), (.5, 1), (1, 100)]:
    m = f & (P['pt'] >= lo) & (P['pt'] < hi)
    s['by_pt'][f'{lo}-{hi}'] = dict(per_event=m.sum() / E, ours_label=float(O[m].mean()), alice_dm=float(Ad[m].mean()), ours_dm=float(Od[m].mean()))
for lo, hi in [(0, 10), (10, 25), (25, 50), (50, 100), (100, 150), (150, 1000)]:
    es = (nF >= lo) & (nF < hi); m = f & es[ev]
    s['by_multiplicity'][f'{lo}-{hi}'] = dict(events=int(es.sum()), alice_label=float(A[m].mean()), ours_label=float(O[m].mean()), alice_dm=float(Ad[m].mean()), ours_dm=float(Od[m].mean()), our_clusters=float(nC[es].mean()), alice_particles=float(nF[es].mean()))
s['mc_based'] = {'all_mc_ge17_hits': dict(per_event=float((P['n_hits'] >= 17).sum() / E), alice=float(A[P['n_hits'] >= 17].mean()), ours=float(O[P['n_hits'] >= 17].mean()))}
prim = (P['primary'] == 1) & (P['pt'] > .5)
for lo, hi in [(120, 10 ** 9), (80, 120), (50, 80), (17, 50)]:
    m = prim & (P['n_hits'] >= lo) & (P['n_hits'] < hi)
    s['mc_based'][f'primary_pt_gt_0.5_hits_{lo}-{hi}'] = dict(per_event=float(m.sum() / E), alice=float(A[m].mean()), ours=float(O[m].mean()))
big = C['n_hits'] >= 17
s['purity'] = dict(alice_tracks_gt_0p9=float((R['maj_hits'] / R['n_hits'] > .9).mean()), alice_tracks_median=float(np.median(R['maj_hits'] / R['n_hits'])),
                   ours_clusters_ge17_gt_0p9=float((C['maj_hits'][big] / C['n_hits'][big] > .9).mean()), ours_clusters_ge17_median=float(np.median(C['maj_hits'][big] / C['n_hits'][big])))
s['found_per_event'] = dict(alice=float(A.sum() / E), ours=float(O.sum() / E), both=float((A & O).sum() / E), alice_only=float((A & ~O).sum() / E), ours_only=float((O & ~A).sum() / E))
(OUT / 'summary.tmp.json').write_text(json.dumps(s, indent=1)); (OUT / 'summary.tmp.json').replace(OUT / 'summary.json')
print(json.dumps(s, indent=1))
