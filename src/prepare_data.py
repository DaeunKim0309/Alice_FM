"""Build the prepared ALICE dataset from the raw ROOT files and plan/split_plan.npz (layout read by
run_disjoint_pipeline.load_data: data.npy [hit_q, x, y, z] float32, tid.npy, noise.npy, codes0/1.npy, size.npy,
off.npy, provenance.npy, splits.npz, manifest.json).

Stages (run.sh prepare runs them in order):
  extract PLAN_DIR RAW_DIR OUT [--workers N] [--limit SPLIT=N,...]   env with uproot
      Reads every planned event, checks its hit count against the plan, sets hit_q <= 0 to 6.0.
      tid = hit_mc0 (unlabelled -> 1e6), noise = hit_mc0 < 0. --limit keeps the first N events of each named split
      (a small dataset for the smoke test; the other splits are kept whole unless named).
  codes OUT [--gpus 0,1,...] [--workers N]                            torch env
      Hilbert codes H (x,y,z) and TH (y,x,z) on the ALICE grid, one process per GPU (CPU processes without --gpus).
  mc17 OUT DST [--min-hits 17]                                        numpy only
      Ground-truth view for the adapter: tid = particle for hits of MC particles with >= 17 hits in the event,
      one noise id (1e6) for all other hits. Shares the other arrays with OUT through relative symlinks.
  verify OUT [--reference OLD_DATASET]                                numpy (+ torch for the code check)
      Plan consistency, file-disjoint splits, codes recomputed on CPU for a sample; with --reference (the 230k
      dataset of the original machine) every event that exists there must be identical in all arrays.
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NOISE_ID = 10 ** 6
CHARGE_FIX = 6.0


def read_plan(plan_dir):
    z = np.load(Path(plan_dir) / 'split_plan.npz')
    meta = json.loads((Path(plan_dir) / 'split_plan.json').read_text())
    splits = {k[6:]: z[k] for k in z.files if k.startswith('split_')}
    return z['file_index'], z['entry'], z['nhits'], splits, meta


def fill(job):
    import uproot
    path, entries, starts, sizes, out = job
    with uproot.open(path) as f:
        a = f['fmTree'].arrays(['hit_q', 'hit_x', 'hit_y', 'hit_z', 'hit_mc0'], library='np')
    data = np.load(out / 'data.npy', mmap_mode='r+'); tid = np.load(out / 'tid.npy', mmap_mode='r+')
    noise = np.load(out / 'noise.npy', mmap_mode='r+')
    fixed = 0
    for e, s, n0 in zip(entries, starts, sizes):
        mc = a['hit_mc0'][e].astype(np.int64); n = len(mc)
        if n != n0: raise RuntimeError(f'{path} entry {e}: {n} hits, plan says {n0} (different raw file?)')
        q = a['hit_q'][e].astype(np.float32); bad = q <= 0; fixed += int(bad.sum()); q[bad] = CHARGE_FIX
        data[s:s + n] = np.stack([q, a['hit_x'][e], a['hit_y'][e], a['hit_z'][e]], 1)
        tid[s:s + n] = np.where(mc < 0, NOISE_ID, mc); noise[s:s + n] = mc < 0
    data.flush(); tid.flush(); noise.flush()
    return fixed


def extract(plan_dir, raw, out, workers, limit):
    t0 = time.time()
    file_index, entry, nhits, splits, pmeta = read_plan(plan_dir)
    if limit:
        keep = {s: (v[:limit[s]] if s in limit else v) for s, v in splits.items()}
        sel = np.sort(np.concatenate(list(keep.values())))
        new_of = np.full(len(file_index), -1, np.int64); new_of[sel] = np.arange(len(sel))
        splits = {s: new_of[v] for s, v in keep.items()}
        file_index, entry, nhits = file_index[sel], entry[sel], nhits[sel]
        plan_index = sel
    else:
        plan_index = np.arange(len(file_index))
    names = pmeta['file_names']
    missing = [n for n in sorted({names[i] for i in np.unique(file_index)}) if not (raw / n).exists()]
    if missing: raise FileNotFoundError(f'{len(missing)} raw files missing in {raw}, e.g. {missing[:3]}')
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'manifest.json').exists(): raise RuntimeError(f'{out} already has a dataset')
    size = nhits.astype(np.int64); off = np.r_[0, np.cumsum(size)].astype(np.int64); P = int(off[-1])
    np.save(out / 'size.npy', size); np.save(out / 'off.npy', off)
    np.save(out / 'provenance.npy', np.stack([file_index, entry], 1).astype(np.int64))
    np.save(out / 'plan_index.npy', plan_index)
    np.savez(out / 'splits.npz', **splits)
    np.lib.format.open_memmap(out / 'data.npy', 'w+', np.float32, (P, 4)).flush()
    np.lib.format.open_memmap(out / 'tid.npy', 'w+', np.int64, (P,)).flush()
    np.lib.format.open_memmap(out / 'noise.npy', 'w+', np.bool_, (P,)).flush()
    jobs = {}
    for k in range(len(file_index)):
        j = jobs.setdefault(int(file_index[k]), ([], [], []))
        j[0].append(int(entry[k])); j[1].append(int(off[k])); j[2].append(int(size[k]))
    print(f'extract: {len(file_index)} events, {P} hits from {len(jobs)} files', flush=True)
    fixed, done = 0, 0
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(fill, [(str(raw / names[fi]), e, s, n, out) for fi, (e, s, n) in jobs.items()], chunksize=2):
            fixed += r; done += 1
            if done % 500 == 0: print(f'  {done}/{len(jobs)} files, {time.time() - t0:.0f} s', flush=True)
    meta = dict(source=str(raw), plan=str(Path(plan_dir).resolve()), files_total=pmeta['raw_files'], seed=pmeta['seed'],
                counts={s: int(len(v)) for s, v in splits.items()}, points=P,
                points_per_split={s: int(size[v].sum()) for s, v in splits.items()},
                mean_hits_per_split={s: float(size[v].mean()) for s, v in splits.items()}, max_hits=int(size.max()),
                min_hits=pmeta['min_hits'], labelled_splits=pmeta['labelled_splits'], nonpositive_charge_hits=fixed,
                charge_fix=pmeta['charge_fix'], columns=pmeta['columns'],
                tid='hit_mc0; unlabelled (hit_mc0<0) -> 1e6, one noise id per event', estats=pmeta['estats'],
                estats_note=pmeta['estats_note'], file_names=names, limited=limit or None,
                extract_seconds=time.time() - t0, codes_pending_from=0)
    (out / 'manifest.json').write_text(json.dumps(meta, indent=1))
    print(f'extract done: {P} hits, {fixed} charges fixed, {time.time() - t0:.0f} s', flush=True)


def codes_range(job):
    out, s, t, device, chunk = job
    import torch
    torch.set_num_threads(1 if device is None else 4)
    sys.path.insert(0, str(HERE))
    from alice_common import alice_codes
    if device is not None: torch.cuda.set_device(device)
    x = np.load(out / 'data.npy', mmap_mode='r')
    c = [np.load(out / f'codes{o}.npy', mmap_mode='r+') for o in range(2)]
    t0 = time.time()
    for a in range(s, t, chunk):
        b = min(t, a + chunk); xyz = np.array(x[a:b, 1:4])
        for o in range(2):
            c[o][a:b] = alice_codes(xyz, o, None if device is None else f'cuda:{device}')
        if device is not None and (a - s) // chunk % 50 == 0:
            print(f'  gpu {device}: {b - s}/{t - s} hits, {time.time() - t0:.0f} s', flush=True)
    for o in range(2): c[o].flush()
    return t - s


def codes(out, gpus, workers):
    t0 = time.time()
    meta = json.loads((out / 'manifest.json').read_text()); P = meta['points']
    for o in range(2):
        if not (out / f'codes{o}.npy').exists():
            np.lib.format.open_memmap(out / f'codes{o}.npy', 'w+', np.int64, (P,)).flush()
    if gpus:
        cuts = np.linspace(0, P, len(gpus) + 1).astype(np.int64)
        jobs = [(out, int(cuts[i]), int(cuts[i + 1]), g, 4_000_000) for i, g in enumerate(gpus)]
        import multiprocessing as mp
        with ProcessPoolExecutor(len(gpus), mp_context=mp.get_context('spawn')) as ex:
            done = sum(ex.map(codes_range, jobs))
    else:
        step = 250_000
        with ProcessPoolExecutor(workers) as ex:
            done = sum(ex.map(codes_range, [(out, s, min(P, s + step), None, step) for s in range(0, P, step)], chunksize=4))
    assert done == P
    meta.pop('codes_pending_from', None)
    meta.update(hilbert=dict(grid_cm=0.25, bits=11, offset_cm=256, codes0='H (x,y,z)', codes1='TH (y,x,z)'),
                codes_seconds=time.time() - t0, codes_device=f'cuda {gpus}' if gpus else f'cpu x{workers}')
    (out / 'manifest.json').write_text(json.dumps(meta, indent=1))
    print(f'codes done: {P} hits, {time.time() - t0:.0f} s', flush=True)


def mc17_chunk(job):
    src, dst, events, min_hits = job
    off = np.load(src / 'off.npy'); old = np.load(src / 'tid.npy', mmap_mode='r')
    tid = np.load(dst / 'tid.npy', mmap_mode='r+'); noise = np.load(dst / 'noise.npy', mmap_mode='r+')
    kept, nh, parts = 0, 0, 0
    for e in events:
        s, t = int(off[e]), int(off[e + 1]); mc = np.asarray(old[s:t])
        u, inv, c = np.unique(mc, return_inverse=True, return_counts=True)
        good = (c >= min_hits) & (u != NOISE_ID); keep = good[inv]
        tid[s:t] = np.where(keep, mc, NOISE_ID); noise[s:t] = ~keep
        kept += int(keep.sum()); nh += t - s; parts += int(good.sum())
    tid.flush(); noise.flush()
    return kept, nh, parts, len(events)


def mc17(src, dst, min_hits, workers):
    t0 = time.time()
    meta = json.loads((src / 'manifest.json').read_text())
    if 'codes_pending_from' in meta: raise RuntimeError('run the codes stage first')
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / 'manifest.json').exists(): raise RuntimeError(f'{dst} already exists')
    rel = Path('..') / src.name if src.parent.resolve() == dst.parent.resolve() else src.resolve()
    for name in ('data.npy', 'codes0.npy', 'codes1.npy', 'size.npy', 'off.npy', 'splits.npz', 'provenance.npy'):
        if not (dst / name).is_symlink(): (dst / name).symlink_to(rel / name)
    off = np.load(src / 'off.npy'); P = int(off[-1])
    np.lib.format.open_memmap(dst / 'tid.npy', 'w+', np.int64, (P,)).flush()
    np.lib.format.open_memmap(dst / 'noise.npy', 'w+', np.bool_, (P,)).flush()
    chunks = np.array_split(np.arange(len(off) - 1), max(64, workers * 4))
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(mc17_chunk, [(src, dst, c, min_hits) for c in chunks]))
    kept, nh, parts, nev = map(sum, zip(*res))
    meta.update(source_dataset=str(src.resolve()),
                tid=f'hit_mc0 for hits of MC particles with >= {min_hits} hits in the event (ALICE-reconstructed or not); every other hit -> 1e6 (one noise id per event)',
                noise=f'True for unlabelled hits and hits of particles with < {min_hits} hits',
                mcmin=dict(min_hits=min_hits, hit_fraction_all=kept / nh, particles_per_event=parts / nev,
                           note='ALICE reco tracks have >= 18 clusters; findable (mc_flag bit4) particles are a subset of this ground truth'),
                mcmin_seconds=time.time() - t0)
    (dst / 'manifest.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta['mcmin'], indent=1), f'{time.time() - t0:.0f} s', flush=True)


def verify(out, reference):
    t0 = time.time()
    meta = json.loads((out / 'manifest.json').read_text()); assert 'codes_pending_from' not in meta, 'codes missing'
    size = np.load(out / 'size.npy'); off = np.load(out / 'off.npy'); prov = np.load(out / 'provenance.npy')
    with np.load(out / 'splits.npz') as z: splits = {k: z[k] for k in z.files}
    assert off[-1] == meta['points'] and np.array_equal(np.diff(off), size)
    allids = np.concatenate(list(splits.values())); assert len(np.unique(allids)) == len(allids) == len(size)
    fu = {k: set(prov[v, 0].tolist()) for k, v in splits.items()}
    for a in splits:
        for b in splits:
            if a < b: assert not fu[a] & fu[b], f'splits {a} and {b} share a file'
    data = np.load(out / 'data.npy', mmap_mode='r'); c0 = np.load(out / 'codes0.npy', mmap_mode='r'); c1 = np.load(out / 'codes1.npy', mmap_mode='r')
    sys.path.insert(0, str(HERE)); from alice_common import alice_codes
    rng = np.random.default_rng(0)
    for e in rng.choice(len(size), min(50, len(size)), replace=False):
        s, t = int(off[e]), int(off[e + 1]); xyz = np.asarray(data[s:t, 1:4])
        assert np.array_equal(alice_codes(xyz, 0), c0[s:t]) and np.array_equal(alice_codes(xyz, 1), c1[s:t]), f'codes differ, event {e}'
        assert (data[s:t, 0] > 0).all()
    print(f'verify: {len(size)} events, splits {meta["counts"]}, codes of 50 events match the CPU path', flush=True)
    if reference:
        ref = Path(reference); roff = np.load(ref / 'off.npy'); rprov = np.load(ref / 'provenance.npy')
        pidx = np.load(out / 'plan_index.npy'); inref = np.flatnonzero(pidx < len(rprov))
        arrays = {k: (np.load(out / f'{k}.npy', mmap_mode='r'), np.load(ref / f'{k}.npy', mmap_mode='r')) for k in ('data', 'tid', 'noise', 'codes0', 'codes1')}
        with np.load(ref / 'splits.npz') as z: rsplit = {k: set(z[k].tolist()) for k in z.files}
        for e in inref:
            r = int(pidx[e]); assert np.array_equal(prov[e], rprov[r]), (e, r)
            s, t, rs, rt = int(off[e]), int(off[e + 1]), int(roff[r]), int(roff[r + 1])
            for k, (a, b) in arrays.items():
                assert np.array_equal(a[s:t], b[rs:rt]), f'{k} differs from the reference, event {e} (reference {r})'
        for k, v in splits.items():
            ok = [int(pidx[e]) in rsplit[k] for e in v if pidx[e] < len(rprov)]
            assert all(ok), f'split {k}: an event changed split'
        print(f'verify: {len(inref)} events identical to the reference dataset {ref} (data, tid, noise, codes, split)', flush=True)
    meta['verified_at'] = time.strftime('%Y-%m-%d %H:%M:%S'); (out / 'manifest.json').write_text(json.dumps(meta, indent=1))
    print(f'verify done, {time.time() - t0:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='stage', required=True)
    e = sp.add_parser('extract'); e.add_argument('plan', type=Path); e.add_argument('raw', type=Path); e.add_argument('out', type=Path)
    e.add_argument('--workers', type=int, default=16); e.add_argument('--limit', default='')
    c = sp.add_parser('codes'); c.add_argument('out', type=Path); c.add_argument('--gpus', default=''); c.add_argument('--workers', type=int, default=16)
    m = sp.add_parser('mc17'); m.add_argument('out', type=Path); m.add_argument('dst', type=Path); m.add_argument('--min-hits', type=int, default=17)
    m.add_argument('--workers', type=int, default=8)
    v = sp.add_parser('verify'); v.add_argument('out', type=Path); v.add_argument('--reference', default='')
    a = ap.parse_args()
    if a.stage == 'extract':
        limit = {kv.split('=')[0]: int(kv.split('=')[1]) for kv in a.limit.split(',') if kv}
        extract(a.plan, a.raw.resolve(), a.out.resolve(), a.workers, limit)
    elif a.stage == 'codes':
        codes(a.out.resolve(), [int(g) for g in a.gpus.split(',') if g.strip()], a.workers)
    elif a.stage == 'mc17':
        mc17(a.out.resolve(), a.dst.resolve(), a.min_hits, a.workers)
    else:
        verify(a.out.resolve(), a.reference)


if __name__ == '__main__':
    main()
