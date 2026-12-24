import json, sys, time, urllib.request
import numpy as np, jax, jax.numpy as jnp
URL='https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt'
print('downloading corpus...',flush=True)
req=urllib.request.Request(URL, headers={'Range':'bytes=0-67108863'})
data=urllib.request.urlopen(req, timeout=180).read()
TOKENS=(np.frombuffer(data.decode('utf-8',errors='ignore').encode('utf-8'), dtype=np.uint8).astype(np.int32)+1)
print('corpus tokens', len(TOKENS), 'device', jax.devices()[0], flush=True)
CUR={'moe':None,'ngram':None}
def ln(x,g,b):
    xf=x.astype(jnp.float32)
    mu=xf.mean(-1,keepdims=True); var=xf.var(-1,keepdims=True)
    return ((xf-mu)/jnp.sqrt(var+1e-5)*g.astype(jnp.float32)+b.astype(jnp.float32)).astype(jnp.bfloat16)
def lin(x,w,b):
    return x.astype(jnp.bfloat16) @ w.astype(jnp.bfloat16) + b.astype(jnp.bfloat16)
def init_layer(k,D,mode,E):
    ks=jax.random.split(k,14)
    n=lambda i,shape: jax.random.normal(ks[i],shape)*0.02
    z=lambda shape: jnp.zeros(shape)
    layer={'ln1g':jnp.ones(D),'ln1b':z((D,)),'wqkv':n(0,(D,3*D)),'bqkv':z((3*D,)),'wo':n(1,(D,D)),'bo':z((D,)),'ln2g':jnp.ones(D),'ln2b':z((D,))}
    if mode=='moe':
        layer['router']=n(8,(D,E)); layer['w1e']=n(9,(E,D,4*D)); layer['b1e']=z((E,4*D)); layer['w2e']=n(10,(E,4*D,D)); layer['b2e']=z((E,D))
    else:
        layer['w1']=n(2,(D,4*D)); layer['b1']=z((4*D,)); layer['w2']=n(3,(4*D,D)); layer['b2']=z((D,))
    return layer
def init_params(key,D,LAYERS,SEQ,mode,E,ng_rows,ng_dim):
    ks=jax.random.split(key,LAYERS+4)
    params={'emb':jax.random.normal(ks[0],(257,D))*0.02,'pos':jax.random.normal(ks[1],(SEQ,D))*0.02,'layers':[init_layer(ks[2+i],D,mode,E) for i in range(LAYERS)],'lnf_g':jnp.ones(D),'lnf_b':jnp.zeros(D)}
    if ng_rows:
        params['ng_table']=jax.random.normal(ks[LAYERS+2],(ng_rows,ng_dim))*0.02
        params['ng_proj']=jax.random.normal(ks[LAYERS+3],(ng_dim,D))*0.02
    return params
def moe_ffn(L,y,B,T,D):
    E=CUR['moe']['E']; KK=CUR['moe']['K']; CAP=CUR['moe']['CAP']
    xf=y.reshape(B*T,D)
    probs=jax.nn.softmax((xf @ L['router'].astype(jnp.bfloat16)).astype(jnp.float32),axis=-1)
    tw,ti=jax.lax.top_k(probs,KK)
    tw=(tw/jnp.sum(tw,axis=-1,keepdims=True)).astype(jnp.bfloat16)
    ex=ti.reshape(-1); wt=tw.reshape(-1)
    tok=jnp.repeat(jnp.arange(B*T),KK)
    order=jnp.argsort(ex,stable=True)
    exs=ex[order]; toks=tok[order]; wts=wt[order]
    counts=jnp.bincount(exs,length=E)
    starts=jnp.concatenate([jnp.zeros(1,dtype=jnp.int32),jnp.cumsum(counts)[:-1]])
    slots=jnp.arange(E*CAP); eof=slots//CAP; off=slots%CAP
    gpos=starts[eof]+off; valid=(off<counts[eof]).astype(jnp.bfloat16)
    gc=jnp.clip(gpos,0,B*T*KK-1)
    xg=xf[toks[gc]].reshape(E,CAP,D)
    hh=jax.nn.gelu(jnp.einsum('ecd,edf->ecf',xg,L['w1e'].astype(jnp.bfloat16))+L['b1e'].astype(jnp.bfloat16)[:,None,:],approximate=True)
    oo=jnp.einsum('ecf,efd->ecd',hh,L['w2e'].astype(jnp.bfloat16))+L['b2e'].astype(jnp.bfloat16)[:,None,:]
    oo=oo.reshape(E*CAP,D)*(wts[gc]*valid)[:,None].astype(jnp.bfloat16)
    out=jnp.zeros((B*T,D),dtype=jnp.bfloat16).at[toks[gc]].add(oo)
    return out.reshape(B,T,D)
def forward(params,x,HEADS):
    B,T=x.shape; D=params['emb'].shape[1]; HD=D//HEADS
    h=(params['emb'][x]+params['pos'][:T]).astype(jnp.bfloat16)
    if CUR['ngram'] is not None:
        bb=jnp.clip(x.astype(jnp.uint32)-jnp.uint32(1),jnp.uint32(0),jnp.uint32(255))
        b1=jnp.concatenate([jnp.zeros((B,1),dtype=jnp.uint32),bb[:,:-1]],axis=1)
        b2=jnp.concatenate([jnp.zeros((B,2),dtype=jnp.uint32),bb[:,:-2]],axis=1)
        hh3=((b2*jnp.uint32(257)+b1)*jnp.uint32(257)+bb)*jnp.uint32(2654435761)
        hh3=(hh3>>jnp.uint32(16))^hh3
        idx=jnp.mod(hh3,jnp.uint32(CUR['ngram']['rows'])).astype(jnp.int32)
        ng=params['ng_table'][idx].astype(jnp.bfloat16)
        h=h+(ng @ params['ng_proj'].astype(jnp.bfloat16)).astype(jnp.bfloat16)
    for L in params['layers']:
        y=ln(h,L['ln1g'],L['ln1b'])
        qkv=lin(y,L['wqkv'],L['bqkv']).reshape(B,T,3,HEADS,HD)
        q=qkv[:,:,0].transpose(2,0,1,3); k=qkv[:,:,1].transpose(2,0,1,3); v=qkv[:,:,2].transpose(2,0,1,3)
        o=jax.nn.dot_product_attention(q,k,v,is_causal=True).transpose(1,2,0,3).reshape(B,T,D)
        h=h+lin(o,L['wo'],L['bo'])
        y2=ln(h,L['ln2g'],L['ln2b'])
        if 'w1e' in L:
            h=h+moe_ffn(L,y2,B,T,D)
        else:
            h=h+lin(jax.nn.gelu(lin(y2,L['w1'],L['b1']),approximate=True),L['w2'],L['b2'])
    h=ln(h,params['lnf_g'],params['lnf_b'])
    return lin(h,params['emb'].T,jnp.zeros(257))
def loss_fn(params,x,y,HEADS):
    logits=forward(params,x,HEADS)
    logp=jax.nn.log_softmax(logits.astype(jnp.float32),axis=-1)
    return (-jnp.take_along_axis(logp,y[:,:,None],axis=2)[:,:,0]).mean()
def run_config(cfg):
    name=cfg['name']; D=cfg['D']; LAYERS=cfg['L']; HEADS=cfg['H']; SEQ=cfg['SEQ']; BS=cfg['BS']
    mode=cfg.get('mode','dense'); Ecount=cfg.get('E',0); Ktop=cfg.get('K',2); M=BS*SEQ
    CUR['moe']={'E':Ecount,'K':Ktop,'CAP':int(M*Ktop//Ecount*1.25)} if mode=='moe' else None
    CUR['ngram']={'rows':cfg.get('ng_rows',0),'dim':cfg.get('ng_dim',0)} if cfg.get('ng_rows') else None
    print('CONFIG-START',name,cfg,'CUR',CUR,flush=True)
    rng=np.random.default_rng(0)
    def make_batch():
        starts=rng.integers(0,len(TOKENS)-SEQ-1,size=BS)
        x=np.stack([TOKENS[s:s+SEQ] for s in starts]); y=np.stack([TOKENS[s+1:s+SEQ+1] for s in starts])
        return jnp.asarray(x), jnp.asarray(y)
    def step_fn(params,m,v,x,y,s):
        loss,grads=jax.value_and_grad(lambda p: loss_fn(p,x,y,HEADS))(params)
        t=s+1.0; lr=1e-3; bc1=1.0-0.9**t; bc2=1.0-0.999**t
        upd=jax.tree_util.tree_map(lambda p,g,mm,vv: lr*((0.9*mm+0.1*g)/bc1)/(jnp.sqrt((0.999*vv+0.001*g*g)/bc2)+1e-8), params,grads,m,v)
        params=jax.tree_util.tree_map(lambda p,u: p-u, params,upd)
        m=jax.tree_util.tree_map(lambda mm,g: 0.9*mm+0.1*g, m,grads)
        v=jax.tree_util.tree_map(lambda vv,g: 0.999*vv+0.001*g*g, v,grads)
        return loss,params,m,v
    step=jax.jit(step_fn, donate_argnums=(0,1,2))
    try:
        params=init_params(jax.random.PRNGKey(0),D,LAYERS,SEQ,mode,Ecount,cfg.get('ng_rows',0),cfg.get('ng_dim',0))
        if cfg.get('pdtype')=='bf16': params=jax.tree_util.tree_map(lambda a: a.astype(jnp.bfloat16), params)
        nparams=int(sum(p.size for p in jax.tree_util.tree_leaves(params)))
        m=jax.tree_util.tree_map(jnp.zeros_like,params); v=jax.tree_util.tree_map(jnp.zeros_like,params)
        x0,y0=make_batch()
        t0=time.time(); loss,params,m,v=step(params,m,v,x0,y0,0.0); float(loss.block_until_ready()); compile_sec=time.time()-t0
        target=cfg.get('token_target',4000000)
        steps=int(max(25,min(200,target//(BS*SEQ))))
        t0=time.time()
        for i in range(1,steps+1): loss,params,m,v=step(params,m,v,x0,y0,float(i))
        loss.block_until_ready(); elapsed_async=time.time()-t0
        sync_steps=min(30,steps); t0=time.time()
        for i in range(sync_steps):
            loss,params,m,v=step(params,m,v,x0,y0,float(steps+i)); loss.block_until_ready()
        elapsed_sync=time.time()-t0
        real_steps=min(50,steps//2); t0=time.time()
        for i in range(real_steps):
            xb,yb=make_batch(); loss,params,m,v=step(params,m,v,xb,yb,float(steps+sync_steps+i))
        loss.block_until_ready(); elapsed_real=time.time()-t0
        if mode=='moe': flops_per_token=3.0*(LAYERS*((8+16*Ktop)*D*D+4*SEQ*D)+2*D*257)
        else: flops_per_token=3.0*(LAYERS*(24*D*D+4*SEQ*D)+2*D*257)
        if cfg.get('ng_rows'): flops_per_token += 3.0*2*cfg['ng_dim']*D
        tok_async=steps*BS*SEQ/elapsed_async
        active_est=257*D+SEQ*D+LAYERS*(4*D*D+(Ktop*8*D*D if mode=='moe' else 8*D*D)+(D*Ecount if mode=='moe' else 0))
        if cfg.get('ng_rows'): active_est += cfg['ng_dim']*D
        res={'name':name,'mode':mode,'E':Ecount,'K':Ktop,'CAP':(CUR['moe']['CAP'] if CUR['moe'] else 0),'ng_rows':cfg.get('ng_rows',0),'D':D,'L':LAYERS,'H':HEADS,'SEQ':SEQ,'BS':BS,'pdtype':cfg.get('pdtype','fp32'),'total_params':nparams,'active_params_est':int(active_est),'steps':steps,'compile_sec':round(compile_sec,1),'tokens_per_sec_async_fixedbatch':round(tok_async),'tflops_async':round(flops_per_token*tok_async/1e12,1),'tokens_per_sec_synced':round(sync_steps*BS*SEQ/elapsed_sync),'tokens_per_sec_realdata_async':round(real_steps*BS*SEQ/elapsed_real),'final_loss':round(float(loss),4)}
        print('RESULT',json.dumps(res),flush=True)
        return res
    except Exception as e:
        res={'name':name,'mode':mode,'D':D,'L':LAYERS,'SEQ':SEQ,'BS':BS,'error':type(e).__name__+': '+str(e)[:300]}
        print('RESULT',json.dumps(res),flush=True)
        return res
CONFIGS=[
{'name':'base_v2','D':384,'L':6,'H':6,'SEQ':512,'BS':32,'pdtype':'bf16'},
{'name':'xl1024_v2','D':1024,'L':8,'H':8,'SEQ':1024,'BS':32,'pdtype':'bf16'},
{'name':'mega2048_v2','D':2048,'L':6,'H':16,'SEQ':512,'BS':16,'pdtype':'bf16'},
{'name':'dense_d1024_l12','D':1024,'L':12,'H':8,'SEQ':512,'BS':32,'pdtype':'bf16'},
{'name':'moe16_d1024_l12','mode':'moe','E':16,'K':2,'D':1024,'L':12,'H':8,'SEQ':512,'BS':32,'pdtype':'bf16','token_target':2000000},
{'name':'moe16_ngram','mode':'moe','E':16,'K':2,'D':1024,'L':12,'H':8,'SEQ':512,'BS':32,'pdtype':'bf16','token_target':2000000,'ng_rows':1048576,'ng_dim':256},
{'name':'moe8_d1280_l10','mode':'moe','E':8,'K':2,'D':1280,'L':10,'H':10,'SEQ':512,'BS':32,'pdtype':'bf16','token_target':2000000},
{'name':'moe8_ngram','mode':'moe','E':8,'K':2,'D':1280,'L':10,'H':10,'SEQ':512,'BS':32,'pdtype':'bf16','token_target':2000000,'ng_rows':1048576,'ng_dim':256},
]
results=[]
if len(sys.argv)>1: CONFIGS=[c for c in CONFIGS if c['name'] in sys.argv[1:]]
for cfg in CONFIGS:
    results.append(run_config(cfg))
    json.dump(results,open('/tmp/bench4_results.json','w'),indent=2)
print('ALL-CONFIGS-DONE',flush=True)
