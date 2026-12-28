"""Independent H/TH frozen features, concatenated and projected before the tracking head."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor_dependencies'))
import numpy as np
import torch
import run_disjoint_pipeline as P
import track_finding as T


class IndependentEncoder(P.Encoder):
    @torch.no_grad()
    def tracking_features(self,b):
        # Treat the two orders as separate batch rows: no recurrent state crosses orders.
        B,Nmax=b['gidx'].shape
        seq=b['seq'].new_zeros((2*B,Nmax,4))
        oid=torch.zeros((2*B,Nmax),dtype=torch.long,device=seq.device)
        for i,n in enumerate(b['N']):
            seq[i,:n]=b['seq'][i,:n]
            seq[B+i,:n]=b['seq'][i,n:2*n]
            oid[B+i,:n]=1
        _,layers=self(seq,oid,return_layers=True)
        f=torch.stack(layers)
        L,_,_,D=f.shape
        h=f[:,:B].gather(2,b['gidx_h'][None,:,:,None].expand(L,B,Nmax,D))
        th_index=b['gidx']-torch.tensor(b['N'],device=seq.device)[:,None]
        th_index=th_index.clamp_min(0)
        th=f[:,B:].gather(2,th_index[None,:,:,None].expand(L,B,Nmax,D))
        return torch.cat([h,th],dim=-1)


class FusionHead(torch.nn.Module):
    def __init__(self,cfg):
        super().__init__()
        # Initialize the original head first, preserving its baseline seeded weights.
        self.head=P.model_head(cfg)
        self.fusion=torch.nn.Linear(2*cfg['d'],cfg['d']).cuda()

    def forward(self,x,features,**kwargs):
        return self.head(x,self.fusion(features),**kwargs)


def collate_independent(items):
    b=T.collate(items)
    b['gidx_h']=torch.zeros_like(b['gidx'])
    for i,item in enumerate(items):
        b['gidx_h'][i,:len(item['p0'])]=torch.argsort(item['p0'])
    return b


def loader(ev,codes,ids,cfg,train):
    ds=T.TFSet(ev,ids,codes,cfg['estats'])
    sampler=P.BucketBatchSampler(ev['size'][ids],cfg['tf_tokens'],max_batch=8,seed=cfg['seed']) if train else None
    kwargs=dict(collate_fn=collate_independent,num_workers=min(4,cfg['workers']),pin_memory=True)
    if train: kwargs['batch_sampler']=sampler
    else: kwargs['batch_size']=1
    return torch.utils.data.DataLoader(ds,**kwargs),sampler


def compare(source,out):
    paths={'h_th':source,'th_only':ROOT/'runs/th_only_tracking_20261118','fusion':out}
    results={};scores={}
    for name,path in paths.items():
        with np.load(source/'splits.npz') as a,np.load(path/'splits.npz') as b:
            for k in a.files: assert np.array_equal(a[k],b[k]),k
        results[name]=json.loads((path/'results.json').read_text())
        assert results[name]['encoder_checkpoint']==results['h_th']['encoder_checkpoint']
        with np.load(path/'adapter/test_ari_per_event.npz') as z: scores[name]={k:z[k].copy() for k in z.files}
    rng=np.random.default_rng(20261118);comparisons={}
    for name in ('h_th','th_only'):
        comparisons[name]={}
        for k in ('ari','ari_signal'):
            delta=scores['fusion'][k]-scores[name][k];delta=delta[np.isfinite(delta)]
            draws=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(10000)])
            comparisons[name][k]=dict(fusion_minus_baseline=float(delta.mean()),paired_event_bootstrap_95ci=np.quantile(draws,[.025,.975]).tolist(),events=len(delta))
    P.atomic_json(dict(results=results,comparisons=comparisons,note='One seed; bootstrap covers event sampling only. Fusion adds one shared Linear(512,256), 131328 trainable parameters.'),out/'comparison.json')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=ROOT/'runs/feature_values_disjoint_12h_20261115')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--resume',action='store_true')
    a=ap.parse_args();source=a.source.resolve();out=a.out.resolve();out.mkdir(exist_ok=True,parents=True)
    if (out/'protocol.json').exists() and not a.resume: raise RuntimeError('Output exists; use --resume or a new output directory')
    cfg=json.loads((source/'adapter/config.json').read_text());epochs=1 if a.smoke else cfg['adapter_epochs']
    cfg.update(order_mode='independent_h_th_concat',fusion='shared_across_layers_linear_512_256',smoke=a.smoke)
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
    ev,codes,splits,meta=P.load_data(Path(cfg['data']),smoke=a.smoke)
    cfg['counts']={k:len(v) for k,v in splits.items()}
    checkpoint=Path(cfg['encoder_checkpoint'])
    protocol=dict(source=str(source),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),cfg=cfg,epochs=epochs,started_at=P.now_text(),pid=os.getpid(),comparison='Independent shared frozen encoder H and TH passes; concatenate aligned per-layer mixer features; one trainable Linear(512,256) shared across layers. Same original head initialization, splits, batches, 45 epochs and optimizer. Added fusion parameters train with head.')
    if a.resume:
        old=json.loads((out/'protocol.json').read_text())
        for k in ('source','checkpoint_sha256','cfg','epochs'):
            if old[k]!=protocol[k]: raise ValueError('Resume mismatch: '+k)
    else:
        P.atomic_json(protocol,out/'protocol.json');np.savez(out/'splits.npz',**splits)
        snap=out/'source_snapshot';snap.mkdir(exist_ok=True)
        for name in ('run_fusion_tracking.py','track_finding.py','run_disjoint_pipeline.py','common.py'):
            shutil.copy2(ROOT/name,snap/name)
    signal.signal(signal.SIGTERM,P.request_stop);signal.signal(signal.SIGINT,P.request_stop)
    P.status(out,stage='starting',order_mode=cfg['order_mode'],error=None)
    try:
        enc=IndependentEncoder(cfg['d'],cfg['depth'])
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        enc.load_state_dict({k[8:]:v for k,v in ck['model'].items() if k.startswith('encoder.')});del ck
        P.train_adapter(ev,codes,splits,cfg,{'adapter_epochs':epochs},out,str(checkpoint),float('inf'),a.resume,loader_factory=loader,encoder=enc,head_factory=FusionHead)
        if not a.smoke: compare(source,out)
        P.status(out,stage='complete')
    except BaseException as error:
        P.status(out,stage='failed',error=repr(error));raise
if __name__=='__main__':main()
