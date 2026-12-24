import json, math, time, urllib.request
import numpy as np
import jax, jax.numpy as jnp

SEQ=512; BS=32; STEPS=2000; D=384; LAYERS=6; HEADS=6; VOCAB=257
URL='https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt'
print('downloading first 64MB of TinyStories train ...', flush=True)
req=urllib.request.Request(URL, headers={'Range':'bytes=0-67108863'})
data=urllib.request.urlopen(req, timeout=180).read()
text=data.decode('utf-8', errors='ignore')
tokens=(np.frombuffer(text.encode('utf-8'), dtype=np.uint8).astype(np.int32)+1)
print('corpus tokens', len(tokens), flush=True)
rng=np.random.default_rng(0)
def get_batch():
    starts=rng.integers(0, len(tokens)-SEQ-1, size=BS)
    x=np.stack([tokens[s:s+SEQ] for s in starts])
    y=np.stack([tokens[s+1:s+SEQ+1] for s in starts])
    return jnp.asarray(x), jnp.asarray(y)
def ln(x,g,b):
    mu=x.mean(-1, keepdims=True); var=x.var(-1, keepdims=True)
    return (x-mu)/jnp.sqrt(var+1e-5)*g+b
def lin(x,w,b):
    return (x.astype(jnp.bfloat16) @ w.astype(jnp.bfloat16)).astype(jnp.float32)+b
def init_layer(k):
    ks=jax.random.split(k,10)
    n=lambda key,shape: jax.random.normal(ks[key],shape)*0.02
    z=lambda key,shape: jnp.zeros(shape)
    return {'ln1g':jnp.ones(D),'ln1b':z(1,(D,)),'wqkv':n(2,(D,3*D)),'bqkv':z(3,(3*D,)),'wo':n(4,(D,D)),'bo':z(5,(D,)),'ln2g':jnp.ones(D),'ln2b':z(6,(D,)),'w1':n(7,(D,4*D)),'b1':z(8,(4*D,)),'w2':n(9,(4*D,D)),'b2':z(0,(D,))}
def init_params(key):
    ks=jax.random.split(key,LAYERS+3)
    return {'emb':jax.random.normal(ks[0],(VOCAB,D))*0.02,'pos':jax.random.normal(ks[1],(SEQ,D))*0.02,'layers':[init_layer(ks[2+i]) for i in range(LAYERS)],'lnf_g':jnp.ones(D),'lnf_b':jnp.zeros(D)}
def forward(params,x):
    B,T=x.shape
    h=params['emb'][x]+params['pos'][:T]
    mask=jnp.triu(jnp.ones((T,T),dtype=jnp.bool_),k=1)
    for L in params['layers']:
        y=ln(h,L['ln1g'],L['ln1b'])
        qkv=lin(y,L['wqkv'],L['bqkv']).reshape(B,T,3,HEADS,D//HEADS)
        q=qkv[:,:,0].transpose(2,0,1,3); k=qkv[:,:,1].transpose(2,0,1,3); v=qkv[:,:,2].transpose(2,0,1,3)
        att=jnp.einsum('hbid,hbjd->hbij',q,k)/jnp.sqrt(float(D//HEADS))
        att=jnp.where(mask[None,None,:,:],-1e30,att)
        att=jax.nn.softmax(att,axis=-1)
        o=jnp.einsum('hbij,hbjd->hbid',att,v).transpose(1,2,0,3).reshape(B,T,D)
        h=h+lin(o,L['wo'],L['bo'])
        y=ln(h,L['ln2g'],L['ln2b'])
        h=h+lin(jax.nn.gelu(lin(y,L['w1'],L['b1'])),L['w2'],L['b2'])
    h=ln(h,params['lnf_g'],params['lnf_b'])
    return lin(h,params['emb'].T,jnp.zeros(VOCAB))
def loss_fn(params,x,y):
    logits=forward(params,x)
    logp=jax.nn.log_softmax(logits.astype(jnp.float32),axis=-1)
    nll=-jnp.take_along_axis(logp,y[:,:,None],axis=2)[:,:,0]
    return nll.mean()
@jax.jit
def opt_step(params,m,v,x,y,step):
    loss,grads=jax.value_and_grad(loss_fn)(params,x,y)
    t=step+1.0
    lr=1e-3*(1.0-0.8*(step/float(STEPS)))
    bc1=1.0-0.9**t; bc2=1.0-0.999**t
    upd=jax.tree_util.tree_map(lambda p,g,mm,vv: lr*((0.9*mm+0.1*g)/bc1)/(jnp.sqrt((0.999*vv+0.001*g*g)/bc2)+1e-8), params,grads,m,v)
    params=jax.tree_util.tree_map(lambda p,u: p-u, params,upd)
    m=jax.tree_util.tree_map(lambda mm,g: 0.9*mm+0.1*g, m,grads)
    v=jax.tree_util.tree_map(lambda vv,g: 0.999*vv+0.001*g*g, v,grads)
    return loss,params,m,v
params=init_params(jax.random.PRNGKey(0))
nparams=int(sum(p.size for p in jax.tree_util.tree_leaves(params)))
print('params',nparams,'devices',jax.devices(),flush=True)
m=jax.tree_util.tree_map(jnp.zeros_like,params); v=jax.tree_util.tree_map(jnp.zeros_like,params)
x,y=get_batch()
t0=time.time(); loss,params,m,v=opt_step(params,m,v,x,y,0.0); float(loss.block_until_ready()); print('warmup loss',float(loss),'compile_sec',round(time.time()-t0,1),flush=True)
first_loss=float(loss)
t0=time.time()
for step in range(1,STEPS+1):
    x,y=get_batch()
    loss,params,m,v=opt_step(params,m,v,x,y,float(step))
    loss.block_until_ready()
    if step%50==0: print('step',step,'loss',round(float(loss),4),'elapsed',round(time.time()-t0,1),flush=True)
elapsed=time.time()-t0
final_loss=float(loss)
tok_per_sec=STEPS*BS*SEQ/elapsed
print('DONE steps',STEPS,'first_loss',round(first_loss,4),'final_loss',round(final_loss,4),'elapsed_sec',round(elapsed,1),'tokens_per_sec',round(tok_per_sec),flush=True)
leaves=[np.asarray(p) for p in jax.tree_util.tree_leaves(params)]
np.savez('/tmp/pilot_params.npz',*leaves)
metrics={'model':'pure-JAX byte-level GPT, 6 layers, d384, 6 heads','nparams':nparams,'seq':SEQ,'batch':BS,'steps':STEPS,'first_loss':first_loss,'final_loss':final_loss,'train_elapsed_sec':elapsed,'tokens_per_sec':tok_per_sec,'corpus_tokens_sampled':int(len(tokens)),'devices':str(jax.devices()),'sample':''}
json.dump(metrics,open('/tmp/pilot_metrics.json','w'),indent=2)
print('saved params+metrics (pre-generation)',flush=True)
@jax.jit
def next_logits(params,ctx):
    return forward(params,ctx[None,:])[0,-1]
prompt_text='Once upon a time, there was a little'
ptoks=[int(b)+1 for b in prompt_text.encode('utf-8')]
base=np.array(ptoks,dtype=np.int32); reps=(SEQ//len(base))+1; ctx_arr=np.tile(base,reps)[-SEQ:]
gen=[]; np_rng=np.random.default_rng(1)
for i in range(240):
    lg=next_logits(params,jnp.asarray(ctx_arr))
    probs=np.asarray(jax.nn.softmax(lg/0.8))
    nxt=min(256,int(np.searchsorted(np.cumsum(probs), np_rng.random())))
    gen.append(nxt)
    ctx_arr=np.concatenate([ctx_arr[1:],np.array([nxt],dtype=np.int32)])
sample=bytes([t-1 for t in gen if 1<=t<=256]).decode('utf-8',errors='ignore')
print('SAMPLE:',sample.replace(chr(10),' ')[:500],flush=True)
metrics['sample']=sample
json.dump(metrics,open('/tmp/pilot_metrics.json','w'),indent=2)
print('saved final metrics with sample',flush=True)
