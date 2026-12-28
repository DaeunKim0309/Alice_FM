"""Per-hit track assignments of an ALICE adapter run on its test events (torch env).

Same path as track_finding.evaluate (frozen NerfFusion encoder from the pretrain best.pt, FusionHead from
adapter/best.pt, bf16 autocast, assign_points_to_masks option=2), but it keeps the assignments instead of only
the ARI. Checks that the per-event ARI matches adapter/test_ari_per_event.npz.
usage: infer_test.py ADAPTER_RUN OUT_DIR   (test events: the run's --test-events subset if it used one)

Writes pred.npz: ids (dataset event index, test split order), off (offsets into assign), assign (int16, predicted
mask index per hit, -1 = unassigned), score (float16, mask prob x class prob of the chosen mask),
class_probs (float16, events x prototypes x C), ari, ari_signal.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score

TPC = Path(__file__).resolve().parent
sys.path.insert(0, str(TPC))
import run_disjoint_pipeline as P
import run_fusion_tracking as F
import track_finding as T
from run_alice_adapter import loader, encoder_from, model_head
P.model_head = model_head          # honours cfg['num_prototypes'] (150 when absent)

RUN = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()


@torch.no_grad()
def main():
    cfg = json.loads((RUN / 'protocol.json').read_text())['cfg']
    cfg['workers'] = 4
    ev, codes, splits, _ = P.load_data(Path(cfg['data']))
    ids = splits['test'][:cfg['test_events']] if 'test_events' in cfg else splits['test']
    enc, _, _ = encoder_from(cfg['encoder_checkpoint'], cfg)
    enc = enc.cuda().eval().requires_grad_(False)
    torch.manual_seed(cfg['seed']); h = F.FusionHead(cfg)
    ck = torch.load(RUN / 'adapter/best.pt', map_location='cuda', weights_only=False)
    h.load_state_dict(ck['model']); h.eval(); print('head epoch', ck['epoch'] + 1, flush=True); del ck
    dl, _ = loader(ev, codes, ids, cfg, False)
    sizes = ev['size'][ids].astype(np.int64); off = np.concatenate([[0], np.cumsum(sizes)])
    assign = np.empty(off[-1], np.int16); score = np.empty(off[-1], np.float16)
    cps, ari, ari_sig = [], [], []
    t0 = time.time()
    for k, b in enumerate(dl):
        b = {key: (v.cuda() if torch.is_tensor(v) else v) for key, v in b.items()}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            feat = T.backbone_features(enc, b)
            pred = h(None, feat, padding_mask=b['valid'], pretrain=True)
        probs = pred['class_probs'].float(); masks = pred['mask_probs'].float().permute(0, 2, 1)
        res = T.assign_points_to_masks({'pred_probs': probs, 'pred_masks': masks}, option=2)
        N = b['N'][0]; assert N == sizes[k]
        a = res['assignments'][0, :N]
        mx, lab = probs[0].max(-1); adj = torch.where(lab != 0, mx, torch.full_like(mx, -1.))
        sc = (masks[0, :, :N] * adj[:, None]).max(0).values
        assign[off[k]:off[k + 1]] = a.cpu().numpy(); score[off[k]:off[k + 1]] = sc.cpu().numpy()
        cps.append(probs[0].cpu().numpy().astype(np.float16))
        t = b['tid'][0, :N].cpu().numpy(); s = ~b['noise'][0, :N].cpu().numpy(); an = a.cpu().numpy()
        ari.append(adjusted_rand_score(t, an)); ari_sig.append(adjusted_rand_score(t[s], an[s]) if s.sum() > 1 else np.nan)
        if k % 200 == 0: print(k, f'{time.time() - t0:.0f}s', flush=True)
    P.close_loader(dl)
    ari, ari_sig = np.array(ari), np.array(ari_sig)
    with np.load(RUN / 'adapter/test_ari_per_event.npz') as z: ref = z['ari']
    print('mean ARI', ari.mean(), 'signal', np.nanmean(ari_sig), '| stored', ref.mean(), '| max |diff|', np.abs(ari - ref).max(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / 'pred.tmp.npz', ids=ids, off=off, assign=assign, score=score, class_probs=np.stack(cps), ari=ari, ari_signal=ari_sig)
    (OUT / 'pred.tmp.npz').replace(OUT / 'pred.npz')
    print('saved', OUT / 'pred.npz', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    import multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    main()
