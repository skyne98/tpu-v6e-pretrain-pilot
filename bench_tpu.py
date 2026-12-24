import json, time, urllib.request
import numpy as np, jax, jax.numpy as jnp

URL='https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt'
print('downloading corpus...',flush=True)
req=urllib.request.Request(URL, headers={'Range':'bytes=0-67108863'})
data=urllib.request.urlopen(req, timeout=180).read()
TOKENS=(np.frombuffer(data.decode('utf-8',errors='ignore').encode('utf-8'), dtype=np.uint8).astype(np.int32)+1)
print('corpus tokens', len(TOKENS), 'device', jax.devices()[0], flush=True)

def ln(x,g,b):
    mu=x.mean(-1,keepdims=True); var=x.var(-1,keepdims=True)
    return (x-mu)/jnp.sqrt(var+1e-5)*g+b
def lin(x,w,b):
    return (x.astype(jnp.bfloat16) @ w.astype(jnp.bfloat16)).astype(jnp.float32)+b
def init_layer(k,D):
    ks=jax.random.split(k,12)
    n=lambda i,shape: jax.random.normal(ks[i],shape)*0.02
    z=lambda shape: jnp.zeros(shape)
    return {'ln1g':jnp.ones(D),'ln1b':z((D,)),'wqkv':n(0,(D,3*D)),'bqkv':z((3*D,)),'wo':n(1,(D,D)),'bo':z((D,)),'ln2g':jnp.ones(D),'ln2b':z((D,)),'w1':n(2,(D,4*D)),'b1':z((4*D,)),'w2':n(3,(4*D,D)),'b2':z((D,))}
def init_params(key,D,LAYERS,SEQ):
    ks=jax.random.split(key,LAYERS+2)
    return {'emb':jax.random.normal(ks[0],(257,D))*0.02,'pos':jax.random.normal(ks[1],(SEQ,D))*0.02,'layers':[init_layer(ks[2+i],D) for i in range(LAYERS)],'lnf_g':jnp.ones(D),'lnf_b':jnp.zeros(D)}
def forward(params,x,HEADS,ATTN='manual'):
    B,T=x.shape; D=params['emb'].shape[1]; HD=D//HEADS
    h=params['emb'][x]+params['pos'][:T]
    mask=jnp.triu(jnp.ones((T,T),dtype=jnp.bool_),k=1)
    for L in params['layers']:
        y=ln(h,L['ln1g'],L['ln1b'])
        qkv=lin(y,L['wqkv'],L['bqkv']).reshape(B,T,3,HEADS,HD)
        q=qkv[:,:,0].transpose(2,0,1,3); k=qkv[:,:,1].transpose(2,0,1,3); v=qkv[:,:,2].transpose(2,0,1,3)
        if ATTN=='sdpa':
            o=jax.nn.dot_product_attention(q,k,v,is_causal=True).transpose(1,2,0,3).reshape(B,T,D)
        else:
            att=jnp.einsum('hbid,hbjd->hbij',q,k)/jnp.sqrt(float(HD))
            att=jnp.where(mask[None,None,:,:],-1e30,att)
            att=jax.nn.softmax(att,axis=-1)
            o=jnp.einsum('hbij,hbjd->hbid',att,v).transpose(1,2,0,3).reshape(B,T,D)
        h=h+lin(o,L['wo'],L['bo'])
        y=ln(h,L['ln2g'],L['ln2b'])
        h=h+lin(jax.nn.gelu(lin(y,L['w1'],L['b1'])),L['w2'],L['b2'])
    h=ln(h,params['lnf_g'],params['lnf_b'])
    return lin(h,params['emb'].T,jnp.zeros(257))
def loss_fn(params,x,y,HEADS,ATTN='manual'):
    logits=forward(params,x,HEADS,ATTN)
    logp=jax.nn.log_softmax(logits.astype(jnp.float32),axis=-1)
    return (-jnp.take_along_axis(logp,y[:,:,None],axis=2)[:,:,0]).mean()

def run_config(cfg):
    name=cfg['name']; D=cfg['D']; LAYERS=cfg['L']; HEADS=cfg['H']; SEQ=cfg['SEQ']; BS=cfg['BS']
    print('CONFIG-START',name,cfg,flush=True)
    rng=np.random.default_rng(0)
    def make_batch():
        starts=rng.integers(0,len(TOKENS)-SEQ-1,size=BS)
        x=np.stack([TOKENS[s:s+SEQ] for s in starts]); y=np.stack([TOKENS[s+1:s+SEQ+1] for s in starts])
        return jnp.asarray(x), jnp.asarray(y)
    # step defined below, wrapped with jax.jit(step, donate_argnums=(0,1,2))
    def step(params,m,v,x,y,s):
        loss,grads=jax.value_and_grad(lambda p: loss_fn(p,x,y,HEADS,cfg.get('attn','manual')))(params)
        t=s+1.0; lr=1e-3; bc1=1.0-0.9**t; bc2=1.0-0.999**t
        upd=jax.tree_util.tree_map(lambda p,g,mm,vv: lr*((0.9*mm+0.1*g)/bc1)/(jnp.sqrt((0.999*vv+0.001*g*g)/bc2)+1e-8), params,grads,m,v)
        params=jax.tree_util.tree_map(lambda p,u: p-u, params,upd)
        m=jax.tree_util.tree_map(lambda mm,g: 0.9*mm+0.1*g, m,grads)
        v=jax.tree_util.tree_map(lambda vv,g: 0.999*vv+0.001*g*g, v,grads)
        return loss,params,m,v
    step=jax.jit(step, donate_argnums=(0,1,2))
    try:
        params=init_params(jax.random.PRNGKey(0),D,LAYERS,SEQ)
        if cfg.get('pdtype')=='bf16': params=jax.tree_util.tree_map(lambda a: a.astype(jnp.bfloat16), params)
        nparams=int(sum(p.size for p in jax.tree_util.tree_leaves(params)))
        m=jax.tree_util.tree_map(jnp.zeros_like,params); v=jax.tree_util.tree_map(jnp.zeros_like,params)
        x0,y0=make_batch()
        t0=time.time(); loss,params,m,v=step(params,m,v,x0,y0,0.0); float(loss.block_until_ready()); compile_sec=time.time()-t0
        stats=jax.devices()[0].memory_stats() or {}
        steps=int(max(25,min(200,4000000//(BS*SEQ))))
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
        stats2=jax.devices()[0].memory_stats() or {}
        flops_per_token=3.0*(LAYERS*(24*D*D+4*SEQ*D)+2*D*257)
        tok_async=steps*BS*SEQ/elapsed_async
        res={'name':name,'D':D,'L':LAYERS,'H':HEADS,'SEQ':SEQ,'BS':BS,'attn':cfg.get('attn','manual'),'pdtype':cfg.get('pdtype','fp32'),'nparams':nparams,'steps':steps,'compile_sec':round(compile_sec,1),'tokens_per_sec_async_fixedbatch':round(tok_async),'tflops_async':round(flops_per_token*tok_async/1e12,1),'tokens_per_sec_synced':round(sync_steps*BS*SEQ/elapsed_sync),'tokens_per_sec_realdata_async':round(real_steps*BS*SEQ/elapsed_real),'final_loss':round(float(loss),4),'peak_bytes':int(stats2.get('peak_bytes_in_use',0)),'bytes_in_use':int(stats2.get('bytes_in_use',0))}
        print('RESULT',json.dumps(res),flush=True)
        return res
    except Exception as e:
        res={'name':name,'D':D,'L':LAYERS,'H':HEADS,'SEQ':SEQ,'BS':BS,'error':type(e).__name__+': '+str(e)[:220]}
        print('RESULT',json.dumps(res),flush=True)
        return res

CONFIGS=[
{'name':'xl1024_sdpa_bf16','D':1024,'L':8,'H':8,'SEQ':1024,'BS':32,'attn':'sdpa','pdtype':'bf16'},
{'name':'huge1536_sdpa','D':1536,'L':6,'H':12,'SEQ':512,'BS':32,'attn':'sdpa'},
{'name':'mega2048_sdpa','D':2048,'L':6,'H':16,'SEQ':512,'BS':16,'attn':'sdpa'},
{'name':'xl1024_sdpa_bs64','D':1024,'L':8,'H':8,'SEQ':1024,'BS':64,'attn':'sdpa'},
{'name':'wide768_sdpa_bs128_bf16','D':768,'L':6,'H':12,'SEQ':512,'BS':128,'attn':'sdpa','pdtype':'bf16'},
{'name':'base_sdpa_bs128_bf16','D':384,'L':6,'H':6,'SEQ':512,'BS':128,'attn':'sdpa','pdtype':'bf16'},
]
results=[]
for cfg in CONFIGS: results.append(run_config(cfg))
json.dump(results,open('/tmp/bench3_results.json','w'),indent=2)
print('ALL-CONFIGS-DONE',flush=True)
