import torch, numpy as np, struct, time, os
EV='/models/Qwen4-35B-A3B-f2bp-eval'
ids=torch.load(EV+'/wt_ids.pt',map_location='cpu').reshape(-1).to(torch.int32)
ref=torch.load(EV+'/wt_ref_logits_3090.pt',map_location='cpu',weights_only=False)
V=ref[0].shape[1]
n_ctx=2048
n_chunk=2
first=n_ctx//2
n_tok=n_ctx-first-1
assert ids.numel()==n_ctx*n_chunk and V==248320
out_path='/home/fer/.cache/qwen4_wikitext_hfref_llama_logits.bin'
nv=2*((V+1)//2)+4
print('writing',out_path,'nv',nv,'rows',n_tok*n_chunk,flush=True)
with open(out_path,'wb') as f:
    f.write(b'_logits_')
    f.write(struct.pack('<I',n_ctx))
    f.write(struct.pack('<ii',V,n_chunk))
    f.write(ids.numpy().astype(np.int32).tobytes())
    t0=time.time()
    for ci in range(n_chunk):
        logits_all=ref[ci].float()  # rows 0..2046 predicting token row+1
        # llama process_logits rows correspond positions first .. n_ctx-2 inclusive
        rows=logits_all[first:first+n_tok]
        maxl=rows.max(dim=-1,keepdim=True).values
        minl=rows.min(dim=-1,keepdim=True).values.clamp_min(maxl-16.0)
        sum_exp=torch.exp(rows-maxl).sum(dim=-1,keepdim=True)
        logsum=torch.log(sum_exp)
        min_lp=(minl-maxl-logsum).to(torch.float32)
        scale=((maxl-minl).to(torch.float32)/65535.0).squeeze(-1)
        # quantize to uint16 with nearest int same as llama nearest_int via rint
        inv=1.0/scale
        q=torch.where(rows>minl, torch.round(inv[:,None]*(rows-minl)).clamp(0,65535), torch.zeros_like(rows)).to(torch.uint16)
        # if scale zero handled; not zero
        buf=np.empty((n_tok,nv),dtype=np.uint16)
        # first 8 bytes = two float32: scale,min_lp
        meta=np.empty((n_tok,2),dtype=np.float32)
        meta[:,0]=scale.numpy(); meta[:,1]=min_lp.squeeze(-1).numpy()
        buf[:,:4]=meta.view(np.uint16).reshape(n_tok,4)
        buf[:,4:4+V]=q.numpy()
        # padding 0..nv
        buf[:,4+V:]=0
        f.write(buf.tobytes())
        print('chunk',ci,'done',time.time()-t0,flush=True)
print('size',os.path.getsize(out_path),flush=True)
