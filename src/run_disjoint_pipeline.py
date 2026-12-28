"""Time-bounded pretraining -> frozen tracking adapter -> held-out evaluation.
Use --mode benchmark, then --mode run. --smoke checks the complete chain on small subsets.
--resume restores the last checkpoint; random worker masks restart, not bit-exact replay.
"""
import argparse,datetime,gc,json,math,os,random,shutil,signal,time,traceback
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import torch
from common import Encoder,BucketBatchSampler
from pretrain import PretrainSet,collate,worker_init,to_dev
from analysis.try_local_decoder import LocalDecoderMAE
import track_finding as T

STOP=False

def request_stop(signum,frame):
    global STOP
    STOP=True
    print(f'Signal {signum}: checkpoint and stop requested',flush=True)


def atomic_json(value,path):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(value,indent=2)); os.replace(tmp,path)


def atomic_save(value,path):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(value,tmp); os.replace(tmp,path)


def now_text(): return datetime.datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def status(out,**fields):
    p=out/'status.json'; old=json.loads(p.read_text()) if p.exists() else {}
    old.update(fields,updated_at=now_text(),pid=os.getpid()); atomic_json(old,p)


def load_data(path,smoke=False):
    ev={k:np.load(path/f'{k}.npy',mmap_mode='r') for k in ('data','size','off','tid','noise')}
    codes=[np.load(path/f'codes{o}.npy',mmap_mode='r') for o in range(2)]
    with np.load(path/'splits.npz') as z: splits={k:z[k].copy() for k in z.files}
    if smoke:
        splits={k:v[:(64 if k in ('pretrain','adapter_train') else 16)] for k,v in splits.items()}
    meta=json.loads((path/'manifest.json').read_text())
    return ev,codes,splits,meta


def local_collate(items):
    b=collate(items); b['visible_lengths']=[len(x['feats']) for x in items]; b['query_lengths']=[len(x['centroid']) for x in items]
    return b


def close_loader(dl):
    it=getattr(dl,'_iterator',None)
    if it is not None: it._shutdown_workers()


def make_pre(ev,codes,ids,cfg,train):
    code_fn = None
    if cfg.get('serialization') == 'H+DH':
        from diagonal_order import hilbert_codes as code_fn
    elif cfg.get('serialization') == 'H+R':
        from raster_order import codes as code_fn
    ds=PretrainSet(ev,ids,codes,cfg['estats'],K=16,mask_ratio=.6,fixed_seed=None if train else 1234,code_fn=code_fn)
    sampler=BucketBatchSampler(ev['size'][ids],cfg['pre_tokens'],max_batch=cfg['pre_batch'],shuffle=train,seed=cfg['seed'])
    n=cfg['workers'] if train else min(4,cfg['workers'])
    kwargs={'num_workers':n,'pin_memory':True}
    if n: kwargs.update(persistent_workers=True,prefetch_factor=2,worker_init_fn=worker_init)
    dl=torch.utils.data.DataLoader(ds,batch_sampler=sampler,collate_fn=local_collate,**kwargs)
    return dl,sampler


def make_tf(ev,codes,ids,cfg,train):
    ds=T.TFSet(ev,ids,codes,cfg['estats'])
    if train:
        sampler=BucketBatchSampler(ev['size'][ids],cfg['tf_tokens'],max_batch=8,seed=cfg['seed'])
        dl=torch.utils.data.DataLoader(ds,batch_sampler=sampler,collate_fn=T.collate,num_workers=min(4,cfg['workers']),pin_memory=True)
    else:
        sampler=None; dl=torch.utils.data.DataLoader(ds,batch_size=1,collate_fn=T.collate,num_workers=min(4,cfg['workers']),pin_memory=True)
    return dl,sampler


def model_pre(cfg):
    m=LocalDecoderMAE(cfg,neighbors=32); m.feature_values_only=True
    return m.cuda()


def optimizer_pre(m):
    groups=[[],[]]
    for n,p in m.named_parameters(): groups[0 if p.ndim>=2 and 'order_' not in n and 'mask_token' not in n else 1].append(p)
    return torch.optim.AdamW([{'params':groups[0],'weight_decay':.05},{'params':groups[1],'weight_decay':0}],lr=1e-4)


def model_head(cfg):
    h=T.MambaAttentionHead(input_dim=cfg['d'],num_layers=0,num_embedder_layers=0,d_state=64,d_conv=4,expand=2,num_feature_layers=cfg['depth'],num_prototypes=150,embed_method='add',dropout=.1).cuda()
    T.init_head(h,3); return h


def matcher(): return T.PointHungarianMatcher(cost_class=T.W['matched_ce'],cost_dice=T.W['dice'],cost_focal=T.W['focal'])


def set_lr(opt,step,total,warm_fraction):
    warm=max(1,int(total*warm_fraction))
    lr=1e-4*(step+1)/warm if step<warm else 1e-5+9e-5*.5*(1+math.cos(math.pi*min(1.,(step-warm)/max(1,total-warm))))
    for g in opt.param_groups: g['lr']=lr
    return lr


@torch.no_grad()
def eval_pre(m,dl,mode='normal',limit=None):
    m.eval(); total=n=0
    for j,b in enumerate(dl):
        if limit is not None and j>=limit: break
        b=to_dev(b,'cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16): loss,_=m(b,mode)
        count=len(b['target']); total+=loss.item()*count*100; n+=count
    m.train(); return total/max(1,n)


def checkpoint(m,opt,cfg,epoch,step,best,sampler,complete=True):
    return {'model':m.state_dict(),'optimizer':opt.state_dict(),'cfg':cfg,'epoch':epoch,'epoch_complete':complete,'step':step,'best':best,
            'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'sampler_rng':sampler.rng.bit_generator.state,
            'resume_note':'worker RNG streams restart on resume; interrupted epoch may repeat'}


def restore(ck,m,opt,sampler):
    m.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); torch.set_rng_state(ck['torch_rng'].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in ck['cuda_rng']]); sampler.rng.bit_generator.state=ck['sampler_rng']


def benchmark(ev,codes,splits,cfg,out):
    torch.manual_seed(cfg['seed']); results={}
    m=model_pre(cfg); opt=optimizer_pre(m); dl,sampler=make_pre(ev,codes,splits['pretrain'],cfg,True)
    torch.cuda.reset_peak_memory_stats(); timings=[]; it=iter(dl)
    for s in range(64):
        start=time.monotonic(); b=to_dev(next(it),'cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16): loss,_=m(b)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); torch.cuda.synchronize()
        if s>=8: timings.append(time.monotonic()-start)
        if (s+1)%16==0: print('benchmark pretrain',s+1,'loss_cm',loss.item()*100,flush=True)
    peak=torch.cuda.max_memory_allocated()/2**30
    val,_=make_pre(ev,codes,splits['pretrain_val'][:128],cfg,False); t=time.monotonic(); score=eval_pre(m,val); sec=time.monotonic()-t
    results['pretrain']={'seconds_per_step':float(np.mean(timings)),'steps_per_epoch':len(sampler),'validation_seconds_estimate':sec*len(splits['pretrain_val'])/128,'peak_cuda_gib':peak,'benchmark_val_cd_cm':score}
    close_loader(dl); close_loader(val); del dl,val,it,m,opt; gc.collect(); torch.cuda.empty_cache()
    enc=Encoder(cfg['d'],cfg['depth']).cuda().eval().requires_grad_(False); h=model_head(cfg); opt=torch.optim.AdamW(h.parameters(),lr=1e-4,weight_decay=1e-4); match=matcher()
    dl,sampler=make_tf(ev,codes,splits['adapter_train'],cfg,True); timings=[]; it=iter(dl); torch.cuda.reset_peak_memory_stats()
    for s in range(48):
        start=time.monotonic(); b=to_dev(next(it),'cuda'); targets=T.make_targets(b)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            f=T.backbone_features(enc,b); pred=h(None,f,padding_mask=b['valid'],pretrain=True); loss=T.head_loss(pred,targets,b['valid'],match)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(h.parameters(),1.); opt.step(); torch.cuda.synchronize()
        if s>=8: timings.append(time.monotonic()-start)
        if (s+1)%16==0: print('benchmark adapter',s+1,'loss',loss.item(),flush=True)
    val,_=make_tf(ev,codes,splits['adapter_val'][:64],cfg,False); t=time.monotonic(); T.evaluate(enc,h,val,'cuda'); sec=time.monotonic()-t
    results['adapter']={'seconds_per_step':float(np.mean(timings)),'steps_per_epoch':len(sampler),'validation_seconds_estimate':sec*len(splits['adapter_val'])/64,'peak_cuda_gib':torch.cuda.max_memory_allocated()/2**30}
    close_loader(dl); close_loader(val); del dl,val,it,h,enc,opt; gc.collect(); torch.cuda.empty_cache()
    for v in results.values(): v['estimated_seconds_per_epoch']=v['seconds_per_step']*v['steps_per_epoch']+v['validation_seconds_estimate']
    pre_budget=cfg['hours']*3600*.62
    pre_epochs=max(1,min(80,int(pre_budget/(results['pretrain']['estimated_seconds_per_epoch']*1.2))))
    adapter_budget=cfg['hours']*3600-pre_epochs*results['pretrain']['estimated_seconds_per_epoch']*1.2-1800
    tf_epochs=max(1,min(50,int(adapter_budget/(results['adapter']['estimated_seconds_per_epoch']*1.2))))
    plan={'pre_epochs':pre_epochs,'adapter_epochs':tf_epochs,'benchmark':results,'safety_multiplier':1.2,'pretrain_fraction_limit':.62,'final_eval_reserve_seconds':1800,'cfg':cfg}
    atomic_json(plan,out/'plan.json'); print('PLAN',json.dumps(plan),flush=True)
    return plan


def train_pre(ev,codes,splits,cfg,plan,out,deadline,resume):
    d=out/'pretrain'; d.mkdir(exist_ok=True)
    atomic_json(cfg,d/'config.json')
    if (d/'done.json').exists(): return json.loads((d/'done.json').read_text())['best_path']
    torch.manual_seed(cfg['seed']); m=model_pre(cfg); opt=optimizer_pre(m); dl,sampler=make_pre(ev,codes,splits['pretrain'],cfg,True)
    val,_=make_pre(ev,codes,splits['pretrain_val'],cfg,False); diagnostic,_=make_pre(ev,codes,splits['pretrain_val'][:128],cfg,False)
    history=[]; step=0; best=float('inf'); first=0
    if resume and (d/'last.pt').exists():
        ck=torch.load(d/'last.pt',map_location='cuda',weights_only=False); restore(ck,m,opt,sampler); step=ck['step']; best=ck['best']; first=ck['epoch']+int(ck['epoch_complete']); del ck
        history=json.loads((d/'history.json').read_text()) if (d/'history.json').exists() else []
    total=plan['pre_epochs']*len(sampler); end_reason='epochs_completed'
    for ep in range(first,plan['pre_epochs']):
        t=time.monotonic(); run=n=0; partial=False
        for b in dl:
            if STOP:
                atomic_save(checkpoint(m,opt,cfg,ep,step,best,sampler,False),d/'last.pt'); raise InterruptedError('Stop requested during pretraining')
            if time.time()>=deadline: partial=True; end_reason='stage_time_limit'; break
            b=to_dev(b,'cuda'); lr=set_lr(opt,step,total,.05)
            with torch.autocast('cuda',dtype=torch.bfloat16): loss,_=m(b)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite pretraining loss')
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); step+=1
            count=len(b['target']); run+=loss.item()*count*100; n+=count
            if step%100==0:
                status(out,stage='pretrain',epoch=ep+1,planned_epochs=plan['pre_epochs'],step=step,train_cd_cm=run/max(1,n),lr=lr)
                print(f'pretrain epoch {ep+1} step {step} cd {run/max(1,n):.4f} lr {lr:.3g}',flush=True)
        score=eval_pre(m,val)
        if not math.isfinite(score): raise RuntimeError('Nonfinite validation CD')
        rec={'epoch':ep+1,'step':step,'train_cd_cm':run/max(1,n),'val_cd_cm':score,'seconds':time.monotonic()-t,'partial_epoch':partial}
        if (ep+1)%5==0 or ep+1==plan['pre_epochs'] or partial: rec['val128_shuffle_encoder_cd_cm']=eval_pre(m,diagnostic,'shuffle_encoder'); rec['val128_normal_cd_cm']=eval_pre(m,diagnostic)
        improved=score<best; best=min(best,score); ck=checkpoint(m,opt,cfg,ep,step,best,sampler,not partial)
        atomic_save(ck,d/'last.pt')
        if improved: atomic_save(ck,d/'best.pt')
        if (ep+1)%10==0: atomic_save(ck,d/f'epoch_{ep+1:03d}.pt')
        del ck; history.append(rec); atomic_json(history,d/'history.json'); print('PRETRAIN_EPOCH',json.dumps(rec),flush=True)
        status(out,stage='pretrain',epoch=ep+1,step=step,val_cd_cm=score,best_pretrain_cd_cm=best)
        if partial: break
    if not (d/'best.pt').exists(): raise RuntimeError('No valid pretraining checkpoint')
    atomic_json({'best_path':str(d/'best.pt'),'reason':end_reason,'best_val_cd_cm':best},d/'done.json')
    for loader in (dl,val,diagnostic): close_loader(loader)
    del m,opt,dl,val,diagnostic; gc.collect(); torch.cuda.empty_cache()
    return str(d/'best.pt')


def train_adapter(ev,codes,splits,cfg,plan,out,pre_path,deadline,resume,encoder=None,loader_factory=None,head_factory=None):
    d=out/'adapter'; d.mkdir(exist_ok=True)
    atomic_json(dict(cfg,adapter_epochs=plan['adapter_epochs'],encoder_checkpoint=pre_path),d/'config.json')
    if (d/'done.json').exists(): return
    if encoder is None:
        ck=torch.load(pre_path,map_location='cpu',weights_only=False); enc=Encoder(cfg['d'],cfg['depth'],embed=cfg.get('embed','fourier_mlp')).cuda().eval().requires_grad_(False)
        enc.load_state_dict({k[8:]:v for k,v in ck['model'].items() if k.startswith('encoder.')}); del ck
    else:
        enc=encoder.cuda().eval().requires_grad_(False)
    make_tf=loader_factory or globals()['make_tf']
    torch.manual_seed(cfg['seed']); h=(head_factory or model_head)(cfg); opt=torch.optim.AdamW(h.parameters(),lr=1e-4,weight_decay=1e-4); match=matcher()
    dl,sampler=make_tf(ev,codes,splits['adapter_train'],cfg,True); val,_=make_tf(ev,codes,splits['adapter_val'],cfg,False)
    first=step=0; best=-float('inf'); history=[]
    if resume and (d/'last.pt').exists():
        ck=torch.load(d/'last.pt',map_location='cuda',weights_only=False); restore(ck,h,opt,sampler); step=ck['step']; best=ck['best']; first=ck['epoch']+int(ck['epoch_complete']); del ck
        history=json.loads((d/'history.json').read_text()) if (d/'history.json').exists() else []
    total=plan['adapter_epochs']*len(sampler); reason='epochs_completed'
    for ep in range(first,plan['adapter_epochs']):
        t=time.monotonic(); run=n=0; partial=False
        for b in dl:
            if STOP:
                atomic_save(checkpoint(h,opt,cfg,ep,step,best,sampler,False),d/'last.pt'); raise InterruptedError('Stop requested during adapter training')
            if time.time()>=deadline: partial=True; reason='stage_time_limit'; break
            b=to_dev(b,'cuda'); targets=T.make_targets(b); lr=set_lr(opt,step,total,.1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                f=T.backbone_features(enc,b); pred=h(None,f,padding_mask=b['valid'],pretrain=True); loss=T.head_loss(pred,targets,b['valid'],match)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite tracking loss')
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(h.parameters(),1.); opt.step(); step+=1; run+=loss.item(); n+=1
            if step%100==0:
                status(out,stage='adapter',epoch=ep+1,planned_epochs=plan['adapter_epochs'],step=step,train_loss=run/max(1,n),lr=lr)
                print(f'adapter epoch {ep+1} step {step} loss {run/max(1,n):.4f} lr {lr:.3g}',flush=True)
        ari,sig=T.evaluate(enc,h,val,'cuda',save=str(d/'validation_latest.npz'))
        rec={'epoch':ep+1,'step':step,'train_loss':run/max(1,n),'val_ari':ari,'val_ari_signal':sig,'seconds':time.monotonic()-t,'partial_epoch':partial,'peak_mem_gib':round(torch.cuda.max_memory_allocated()/2**30,2)}
        improved=ari>best; best=max(best,ari); ck=checkpoint(h,opt,cfg,ep,step,best,sampler,not partial); ck['encoder_checkpoint']=pre_path; ck['head']=ck['model']
        atomic_save(ck,d/'last.pt')
        if improved: atomic_save(ck,d/'best.pt')
        del ck; history.append(rec); atomic_json(history,d/'history.json'); print('ADAPTER_EPOCH',json.dumps(rec),flush=True)
        status(out,stage='adapter',epoch=ep+1,step=step,val_ari=ari,best_val_ari=best)
        if partial: break
    if not (d/'best.pt').exists(): raise RuntimeError('No valid adapter checkpoint')
    status(out,stage='final_test')
    ck=torch.load(d/'best.pt',map_location='cuda',weights_only=False); h.load_state_dict(ck['model']); best_epoch=ck['epoch']+1; del ck
    test,_=make_tf(ev,codes,splits['test'],cfg,False); ari,sig=T.evaluate(enc,h,test,'cuda',save=str(d/'test_ari_per_event.npz'))
    result={'test_events':len(splits['test']),'test_ari':ari,'test_ari_signal':sig,'adapter_best_epoch':best_epoch,'adapter_best_val_ari':best,'encoder_checkpoint':pre_path,'reason':reason,'completed_at':now_text(),'smoke':cfg['smoke']}
    atomic_json(result,out/'results.json'); atomic_json(result,d/'done.json'); print('FINAL_RESULT',json.dumps(result),flush=True)
    for loader in (dl,val,test): close_loader(loader)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--data',required=True); ap.add_argument('--mode',choices=['benchmark','run'],default='run'); ap.add_argument('--hours',type=float,default=11.5); ap.add_argument('--workers',type=int,default=8); ap.add_argument('--resume',action='store_true'); ap.add_argument('--smoke',action='store_true'); a=ap.parse_args()
    torch.set_num_threads(4); out=Path(a.out).resolve(); out.mkdir(parents=True,exist_ok=True); data=Path(a.data).resolve()
    ev,codes,splits,meta=load_data(data,a.smoke)
    cfg={'d':256,'depth':12,'K':16,'neighbors':32,'feature_values_only':True,'encoder_init':'random; no earlier experiment weights','seed':0,'estats':meta['estats'],'pre_tokens':16000,'pre_batch':32,'tf_tokens':16000,'workers':a.workers,'hours':a.hours,'smoke':a.smoke,'data':str(data),'counts':{k:len(v) for k,v in splits.items()}}
    if a.mode=='benchmark': benchmark(ev,codes,splits,cfg,out); return
    if (out/'results.json').exists(): print('Run already completed:',out,flush=True); return
    if (out/'session.json').exists() and not a.resume: raise RuntimeError('Existing run: pass --resume; refusing to overwrite')
    if a.smoke: plan={'pre_epochs':1,'adapter_epochs':1,'cfg':cfg,'final_eval_reserve_seconds':30,'pretrain_fraction_limit':.62}
    else:
        plan=json.loads((out/'plan.json').read_text())
        for key in ('d','depth','K','neighbors','feature_values_only','seed','estats','pre_tokens','pre_batch','tf_tokens','workers','hours','data','counts'):
            if cfg[key]!=plan['cfg'][key]: raise ValueError(f'Run differs from benchmark configuration: {key}')
    if a.resume:
        session=json.loads((out/'session.json').read_text())
        if time.time()>session['adapter_deadline']: raise RuntimeError('Original time budget has expired; cannot silently extend it')
    else:
        start=time.time(); end=start+a.hours*3600
        session={'started_at':now_text(),'start_unix':start,'hard_end_unix':end,'pretrain_deadline':start+a.hours*3600*.62,'adapter_deadline':end-plan['final_eval_reserve_seconds'],'cfg':cfg,'plan':plan}
        session['environment']={'torch':str(torch.__version__),'cuda':torch.version.cuda,'numpy':np.__version__,'gpu':torch.cuda.get_device_name(0)}
        atomic_json(session,out/'session.json'); np.savez(out/'splits.npz',**splits)
        source_root=Path(__file__).resolve().parent
        for rel in ['run_disjoint_pipeline.py','prepare_disjoint_data.py','common.py','pretrain.py','track_finding.py','hilbert.py','analysis/try_local_decoder.py']:
            dest=out/'source_snapshot'/rel; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source_root/rel,dest)
        for rel in ['train/downstream/trackinghead.py','train/downstream/loss.py','fm4npp/models/embed.py','fm4npp/models/rmsnorm.py','fm4npp/models/mamba2.py']:
            dest=out/'source_snapshot'/'PP_collision'/rel; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source_root.parent/'PP_collision'/rel,dest)
    signal.signal(signal.SIGTERM,request_stop); signal.signal(signal.SIGINT,request_stop)
    status(out,stage='starting',started_at=session['started_at'],hard_end_unix=session['hard_end_unix'],counts=cfg['counts'],smoke=a.smoke)
    try:
        pre_path=train_pre(ev,codes,splits,cfg,plan,out,session['pretrain_deadline'],a.resume)
        if STOP: raise InterruptedError('Stop requested between stages')
        status(out,stage='adapter_starting',encoder_checkpoint=pre_path)
        train_adapter(ev,codes,splits,cfg,plan,out,pre_path,session['adapter_deadline'],a.resume)
        status(out,stage='completed',completed_at=now_text(),results=str(out/'results.json'))
    except InterruptedError as e:
        status(out,stage='interrupted',error=str(e)); print(str(e),flush=True)
    except Exception:
        status(out,stage='failed',error=traceback.format_exc()); raise
if __name__=='__main__':main()
