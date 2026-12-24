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
params0=init_params(jax.random.PRNGKey(0))
z=np.load('/tmp/pilot_params.npz')
arrs=[z[k] for k in z.files]
params=jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(params0), arrs)
print('loaded params leaves', len(arrs), flush=True)
@jax.jit
def next_logits(params,ctx):
    return forward(params,ctx[None,:])[0,-1]
prompt_text='Once upon a time, there was a little girl named Lily. She liked to play'
ptoks=np.array([int(b)+1 for b in prompt_text.encode('utf-8')],dtype=np.int32)
reps=(SEQ//len(ptoks))+1
ctx_arr=np.tile(ptoks,reps)[-SEQ:]
gen=[]; np_rng=np.random.default_rng(7)
for i in range(200):
    lg=next_logits(params,jnp.asarray(ctx_arr))
    probs=np.asarray(jax.nn.softmax(lg/0.8))
    nxt=min(256,int(np.searchsorted(np.cumsum(probs), np_rng.random())))
    gen.append(nxt)
    ctx_arr=np.concatenate([ctx_arr[1:],np.array([nxt],dtype=np.int32)])
sample=bytes([t-1 for t in gen if 1<=t<=256]).decode('utf-8',errors='ignore')
print('SAMPLE2:',sample.replace(chr(10),' ')[:600],flush=True)
open('/tmp/pilot_sample.txt','w').write(prompt_text+sample)
