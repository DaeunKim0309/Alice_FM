"""Small local-decoder pilot. Point encoder and original checkpoints stay unchanged.
Run from any directory: python tpc_mae/analysis/try_local_decoder.py --steps 400
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import Encoder, BunchMAE, load_events, hilbert_codes, chamfer_l1
from pretrain import PretrainSet, collate, to_dev

class LocalDecoderMAE(nn.Module):
    def __init__(self, cfg, neighbors=32):
        super().__init__()
        d=cfg['d']; self.K=cfg['K']; self.neighbors=neighbors
        self.feature_values_only=cfg.get('feature_values_only',False)
        self.encoder=Encoder(d,cfg['depth'],embed=cfg.get('embed','fourier_mlp'))
        self.rel=nn.Sequential(nn.Linear(3,d),nn.GELU(),nn.Linear(d,d))
        self.slots=nn.Parameter(torch.randn(1,self.K,d)*.02)
        self.attn=nn.MultiheadAttention(d,4,batch_first=True)
        self.norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,3))
        nn.init.normal_(self.head[-1].weight,std=.001); nn.init.zeros_(self.head[-1].bias)

    def forward(self,b,mode='normal'):
        f=b['feats']; B,V,_=f.shape
        h,_=self.encoder(f,b['order'][:,None].expand(B,V))
        contexts=[]; feature_values=[]
        # The pilot uses explicit lengths, never padded points, for neighbour selection.
        for i,(nv,nm) in enumerate(zip(b['visible_lengths'],b['query_lengths'])):
            cen=b['centroid'][i,:nm]; xyz=f[i,:nv,1:]
            ix=torch.cdist(cen.float(),xyz.float()).topk(min(self.neighbors,nv),largest=False).indices
            rel=(xyz[ix]-cen[:,None])*10  # relative coordinates in units of 10 cm
            feat=h[i,:nv][ix]
            if mode=='mean_encoder': feat=h[i,:nv].mean(0).expand_as(feat)
            if mode=='shuffle_encoder': feat=h[i,:nv].roll(nv//2,0)[ix]
            if mode in ('zero_encoder','zero_context'): feat=torch.zeros_like(feat)
            if mode in ('zero_geometry','zero_context'): rel=torch.zeros_like(rel)
            # Pad the neighbour dimension by duplication only if an event is tiny.
            ctx=feat+self.rel(rel)
            if ctx.shape[1]<self.neighbors:
                repeat=torch.arange(self.neighbors,device=ctx.device)%ctx.shape[1]
                ctx=ctx[:,repeat]; feat=feat[:,repeat]
            contexts.append(ctx)
            feature_values.append(feat-feat.mean(1,keepdim=True))
        ctx=torch.cat(contexts)
        q=self.slots.expand(len(ctx),-1,-1)
        values=torch.cat(feature_values) if self.feature_values_only else ctx
        out,_=self.attn(q,ctx,values,need_weights=False)
        pred=self.head(self.norm(q+out))
        return chamfer_l1(pred,b['target']),pred

def batch(items):
    b=collate(items)
    b['visible_lengths']=[len(x['feats']) for x in items]
    b['query_lengths']=[len(x['centroid']) for x in items]
    return to_dev(b,'cuda')

@torch.no_grad()
def evaluate(model,items,local):
    model.eval(); modes=['normal','mean_encoder','zero_encoder','zero_geometry','zero_context'] if local else ['normal']
    totals={m:0. for m in modes}; n=0
    for i in range(0,len(items),4):
        b=batch(items[i:i+4]); nm=len(b['target']); n+=nm
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for m in modes:
                loss,_=model(b,m) if local else model(b)
                totals[m]+=loss.item()*nm*100
    model.train()
    return {m:v/n for m,v in totals.items()}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=400); args=ap.parse_args()
    torch.set_num_threads(4)
    root=Path(__file__).resolve().parents[1]; out=root/'runs/local_decoder_pilot'; out.mkdir(exist_ok=True)
    ck=torch.load(root/'runs/pretrain_fps_k16/ckpt.pt',map_location='cpu',weights_only=False); cfg=ck['cfg']
    ev=load_events(); sp=np.load(root/'runs/pretrain_fps_k16/split.npz'); tr=sp['train'][:128]; te=sp['test'][:128]
    codes=[np.zeros(len(ev['data']),dtype=np.int64) for _ in range(2)]
    for e in np.concatenate([tr,te]):
        s,t=ev['off'][e:e+2]
        for o in range(2): codes[o][s:t]=hilbert_codes(ev['data'][s:t,1:4],o)
    ds_te=PretrainSet(ev,te,codes,cfg['estats'],fixed_seed=1234); test=[ds_te[i] for i in range(len(te))]
    results={'steps':args.steps,'lr':1e-4,'train_events':128,'test_events':128,'batch':4,'seed':0,'random_training_masks':True,'init':'original epoch17; local decoder freshly initialized','models':{}}
    for kind in ['original','local']:
        torch.manual_seed(0); rng=np.random.default_rng(0)
        ds=PretrainSet(ev,tr,codes,cfg['estats'])
        model=LocalDecoderMAE(cfg) if kind=='local' else BunchMAE(cfg['d'],cfg['depth'],cfg['dec_depth'],cfg['K'])
        if kind=='local': model.encoder.load_state_dict({k[8:]:v for k,v in ck['model'].items() if k.startswith('encoder.')})
        else: model.load_state_dict(ck['model'])
        model=model.cuda()
        before=evaluate(model,test,kind=='local'); print(kind,'before',before,flush=True)
        decay=[p for n,p in model.named_parameters() if p.ndim>=2 and 'order_' not in n and 'mask_token' not in n]
        no=[p for n,p in model.named_parameters() if not(p.ndim>=2 and 'order_' not in n and 'mask_token' not in n)]
        opt=torch.optim.AdamW([{'params':decay,'weight_decay':.05},{'params':no,'weight_decay':0}],lr=1e-4)
        history=[]
        for step in range(args.steps):
            b=batch([ds[int(i)] for i in rng.choice(len(ds),4,replace=False)])
            with torch.autocast('cuda',dtype=torch.bfloat16): loss,_=model(b)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
            if (step+1)%100==0:
                rec={'step':step+1,'batch_train_cd_cm':loss.item()*100}; history.append(rec); print(kind,rec,flush=True)
        after=evaluate(model,test,kind=='local'); print(kind,'after',after,flush=True)
        results['models'][kind]={'before':before,'after':after,'history':history}
        torch.save({'model':model.state_dict(),'cfg':cfg,'pilot':results},out/f'{kind}.pt')
        (out/'results.json').write_text(json.dumps(results,indent=2))
        del model,opt
if __name__=='__main__': main()
