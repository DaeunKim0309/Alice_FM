"""Scaling report from whatever has finished in RUNS_DIR/TAG (can be run any time).

Writes TAG/report/report.json, report.md and, if matplotlib is available, scaling_pretrain.png,
scaling_downstream.png, val_curves.png and lr_sweep.png.
usage: report.py RUNS_DIR/TAG
"""
import json, sys
from pathlib import Path
import numpy as np

COL = {'M3': '#00b894', 'M4': '#257de0', 'M5': '#f47230'}       # default categorical slots 3, 1, 2 (pairwise validated)
INK, INK2, GRID = '#222222', '#666666', '#e6e6e6'


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def cell_row(tag, c):
    pre, ada, ev = tag / 'pretrain' / c['label'], tag / 'adapter' / c['label'], tag / 'eval' / c['label']
    r = dict(c)
    hist = load(pre / 'history.json') or []
    vals = [h['val_cd_cm'] for h in hist if h.get('val_cd_cm') is not None]
    r.update(pretrain_done=(pre / 'done.json').exists(), epochs_done=len(hist), best_val_cd_cm=min(vals) if vals else None,
             last_val_cd_cm=vals[-1] if vals else None, pretrain_hours=sum(h['seconds'] for h in hist) / 3600 if hist else None,
             peak_lr=(load(pre / 'protocol.json') or {}).get('cfg', {}).get('peak_lr'),
             val_curve=[(h['epoch'] * c['D'], h['val_cd_cm']) for h in hist if h.get('val_cd_cm') is not None])
    res = load(ada / 'results.json'); ah = load(ada / 'adapter/history.json') or []
    r.update(adapter_done=res is not None, test_ari=res and res['test_ari'], test_ari_signal=res and res['test_ari_signal'],
             best_val_ari=res and res['adapter_best_val_ari'], adapter_hours=sum(h['seconds'] for h in ah) / 3600 if ah else None)
    s = load(ev / 'summary.json')
    if s:
        mc = s.get('mc_based', {})
        r.update(eval_done=True, test_events=s['events'], reproduced=s['reproduced_alice_tracks'],
                 found_A=s['label_match']['ours'], found_B=s['double_majority']['ours'],
                 all_mc17=mc.get('all_mc_ge17_hits', {}).get('ours'), prim120=mc.get('primary_pt_gt_0.5_hits_120-1000000000', {}).get('ours'),
                 prim80=mc.get('primary_pt_gt_0.5_hits_80-120', {}).get('ours'), purity90=s.get('purity', {}).get('ours_clusters_ge17_gt_0p9'),
                 extra_per_event=s['extra_tracks_per_event_label_match'],
                 alice=dict(found_A=s['label_match']['alice'], found_B=s['double_majority']['alice'],
                            all_mc17=mc.get('all_mc_ge17_hits', {}).get('alice'), prim120=mc.get('primary_pt_gt_0.5_hits_120-1000000000', {}).get('alice'),
                            prim80=mc.get('primary_pt_gt_0.5_hits_80-120', {}).get('alice'), purity90=s.get('purity', {}).get('alice_tracks_gt_0p9')),
                 by_multiplicity=s.get('by_multiplicity'))
    else:
        r['eval_done'] = False
    return r


def fmt(v, f='{:.3f}', pct=False):
    if v is None: return '—'
    return f'{100 * v:.1f}' if pct else f.format(v)


def markdown(tag, info, rows, sweeps):
    L = [f"# Scaling report: {tag.name}", '', f"Dataset: `{info['dataset']}`; pretrain split {info['pretrain_split']:,} events; "
         f"budget {info['budget_events']:,} events seen per encoder; GPUs {info['gpus']}.", '',
         'Pretraining: same events seen for every cell (epochs = budget / data size), cosine LR (5% warm-up, floor 1e-5), '
         'best validation checkpoint. Adapter: ' + json.dumps(info['grid']['adapter']) + '.', '']
    if sweeps:
        L += ['## Peak LR per model (sweep)', '', '| model | chosen | sweep: LR → val CD (cm) |', '|---|---|---|']
        for m, s in sweeps.items():
            sw = 'single LR in the grid, no sweep' if len(s['sweep']) < 2 else ', '.join(f"{r['peak_lr']:g} → {fmt(r['val_cd_cm'])}" for r in s['sweep'])
            L.append(f"| {m} | {s['peak_lr']:g} | {sw}" + (f" ({s['note']})" if s.get('note') else '') + ' |')
        L.append('')
    models = list(dict.fromkeys(r['model'] for r in rows)); sizes = list(dict.fromkeys(r['label'].split('_', 1)[1] for r in rows))
    for key, title, f in (('best_val_cd_cm', 'Best validation Chamfer distance (cm), lower is better', '{:.3f}'),
                          ('test_ari', 'Test ARI', '{:.3f}'), ('reproduced', 'ALICE tracks reproduced (%)', None),
                          ('prim120', 'Primary pT > 0.5 GeV, ≥ 120 hits, found (A, %)', None)):
        L += [f'## {title}', '', '| model \\ pretrain events | ' + ' | '.join(sizes) + ' |', '|---|' + '---|' * len(sizes)]
        for m in models:
            vals = []
            for sz in sizes:
                r = next((x for x in rows if x['label'] == f'{m}_{sz}'), None)
                vals.append(fmt(r.get(key) if r else None, f or '{:.3f}', pct=f is None))
            L.append(f'| {m} | ' + ' | '.join(vals) + ' |')
        L.append('')
    L += ['## All cells', '', '| cell | epochs | events seen | peak LR | best val CD | pretrain h | test ARI | signal ARI | reproduced % | found A % | found B % | MC≥17 % | prim≥120 % | purity>0.9 % | extra/ev |',
          '|' + '---|' * 15]
    for r in rows:
        L.append(f"| {r['label']} | {r['epochs_done']}/{r['epochs']} | {r['events_seen']:,} | {fmt(r['peak_lr'], '{:g}')} | {fmt(r['best_val_cd_cm'])} | "
                 f"{fmt(r['pretrain_hours'], '{:.1f}')} | {fmt(r['test_ari'])} | {fmt(r['test_ari_signal'])} | {fmt(r.get('reproduced'), pct=True)} | "
                 f"{fmt(r.get('found_A'), pct=True)} | {fmt(r.get('found_B'), pct=True)} | {fmt(r.get('all_mc17'), pct=True)} | {fmt(r.get('prim120'), pct=True)} | "
                 f"{fmt(r.get('purity90'), pct=True)} | {fmt(r.get('extra_per_event'), '{:.1f}')} |")
    a = next((r['alice'] for r in rows if r.get('alice')), None)
    if a:
        L.append(f"| ALICE reco | | | | | | | | | {fmt(a['found_A'], pct=True)} | {fmt(a['found_B'], pct=True)} | {fmt(a['all_mc17'], pct=True)} | "
                 f"{fmt(a['prim120'], pct=True)} | {fmt(a['purity90'], pct=True)} | |")
    L += ['', 'found A/B: share of the particles ALICE built a track for (A: majority with purity > 50% and ≥ 10 of its hits; B: also > 50% of its hits). '
          'MC≥17: all MC particles with ≥ 17 hits (A). Percentages pool all test events.']
    return '\n'.join(L) + '\n'


def plots(tag, rows, sweeps):
    try:
        import matplotlib
        matplotlib.use('Agg'); import matplotlib.pyplot as plt
    except ImportError:
        return 'matplotlib missing: no plots'
    out = tag / 'report'
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                         'axes.edgecolor': '#999999', 'xtick.color': INK2, 'ytick.color': INK2, 'axes.titleweight': 'bold'})
    models = list(dict.fromkeys(r['model'] for r in rows))

    def per_model(ax, key, scale=1., ylab='', ref=None, title=''):
        for m in models:
            rs = sorted([r for r in rows if r['model'] == m and r.get(key) is not None], key=lambda r: r['D'])
            if rs: ax.plot([r['D'] for r in rs], [scale * r[key] for r in rs], marker='o', ms=7, lw=2, color=COL.get(m, INK), mec='white', mew=1.5, label=m)
        if ref is not None:
            from matplotlib.transforms import blended_transform_factory
            ax.axhline(scale * ref, color=INK2, ls='--', lw=1)
            ax.text(.98, scale * ref, 'ALICE reco', transform=blended_transform_factory(ax.transAxes, ax.transData), color=INK2, ha='right', va='top', fontsize=8.5)
        ax.set_xscale('log'); ax.set(xlabel='pretraining events (unique)', ylabel=ylab, title=title); ax.grid(axis='y', color=GRID)
        ax.legend(fontsize=9)
    fig, ax = plt.subplots(figsize=(6.5, 4.6), dpi=130)
    per_model(ax, 'best_val_cd_cm', ylab='best validation Chamfer distance (cm)', title='Pretraining at a fixed budget')
    fig.tight_layout(); fig.savefig(out / 'scaling_pretrain.png', facecolor='white'); plt.close(fig)
    a = next((r['alice'] for r in rows if r.get('alice')), {}) or {}
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.4), dpi=130)
    per_model(axs[0], 'test_ari', ylab='ARI', title='Test ARI')
    per_model(axs[1], 'reproduced', 100, '%', title='ALICE tracks reproduced')
    per_model(axs[2], 'prim120', 100, '%', a.get('prim120'), 'Primary pT>0.5 GeV, ≥120 hits (A)')
    per_model(axs[3], 'purity90', 100, '%', a.get('purity90'), 'Clusters ≥17 hits with purity > 0.9')
    fig.tight_layout(); fig.savefig(out / 'scaling_downstream.png', facecolor='white'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=130)
    sizes = sorted({r['D'] for r in rows}, reverse=True)          # largest (all) solid, then dashed, dotted
    ls = {D: ['-', '--', ':', '-.'][i % 4] for i, D in enumerate(sizes)}
    for r in sorted(rows, key=lambda r: (r['model'], -r['D'])):
        if not r['val_curve']: continue
        x, y = zip(*r['val_curve'])
        ax.plot(np.array(x) / 1e6, y, color=COL.get(r['model'], INK), ls=ls[r['D']], lw=1.8, marker='o', ms=3, label=r['label'])
    ax.set(xlabel='events seen (millions)', ylabel='validation Chamfer distance (cm)', title='Validation curves'); ax.grid(axis='y', color=GRID)
    ax.legend(fontsize=8, ncol=3, handlelength=3.5); fig.tight_layout(); fig.savefig(out / 'val_curves.png', facecolor='white'); plt.close(fig)
    if sweeps:
        fig, ax = plt.subplots(figsize=(6, 4.2), dpi=130)
        for m, s in sweeps.items():
            pts = [(r['peak_lr'], r['val_cd_cm']) for r in s['sweep'] if r['val_cd_cm'] is not None]
            if pts:
                x, y = zip(*pts); ax.plot(x, y, marker='o', color=COL.get(m, INK), lw=2, label=f"{m} (chosen {s['peak_lr']:g})")
        ax.set_xscale('log'); ax.set(xlabel='peak LR', ylabel='validation Chamfer distance (cm)', title='LR sweep (1 epoch)')
        ax.grid(axis='y', color=GRID); ax.legend(fontsize=9); fig.tight_layout(); fig.savefig(out / 'lr_sweep.png', facecolor='white'); plt.close(fig)
    return 'plots written'


def main():
    tag = Path(sys.argv[1]).resolve(); info = load(tag / 'grid_resolved.json')
    if info is None: raise SystemExit(f'{tag}: no grid_resolved.json (has the scheduler run?)')
    (tag / 'report').mkdir(exist_ok=True)
    rows = [cell_row(tag, c) for c in info['cells']]
    sweeps = {m: s for m in info['grid']['models'] if (s := load(tag / 'sweep' / f'{m}_chosen.json'))}
    md = markdown(tag, info, rows, sweeps)
    (tag / 'report' / 'report.md').write_text(md)
    msg = plots(tag, rows, sweeps)
    tmp = tag / 'report' / 'report.tmp.json'
    tmp.write_text(json.dumps(dict(info={k: v for k, v in info.items() if k != 'cells'}, cells=rows, sweeps=sweeps), indent=1, default=str))
    if all(r['eval_done'] for r in rows): tmp.replace(tag / 'report' / 'report.json')     # report.json = all cells finished
    else: tmp.replace(tag / 'report' / 'report_partial.json')
    print(md); print(msg)


if __name__ == '__main__':
    main()
