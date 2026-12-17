import numpy as np
import json, struct, collections

def read(path, ike):
    with open(path, 'rb') as f:
        if ike:
            assert f.read(8)==b'IKE\0MODL'
            f.read(4)
        size=struct.unpack('<Q',f.read(8))[0]
        meta=json.loads(f.read(size))
        start=f.tell()
    if ike:
        print('config',meta['config'])
        meta=meta['tensors']
    meta.pop('__metadata__',None)
    print(path,len(meta),collections.Counter(m['dtype'] for m in meta.values()))
    out={}
    for k,m in meta.items():
        off=m['offset'] if ike else m['data_offsets'][0]
        out[k]=np.memmap(path,mode='r',offset=start+off,shape=tuple(m['shape']),dtype={'BF16':'<u2','F16':'<f2','F32':'<f4'}[m['dtype']])
    return out

def fp(x):
    return (x.astype('uint32')<<16).view('float32') if x.dtype==np.uint16 else x.astype('float32')

q=read('q',False)
i=read('ike',True)
print('only Q',q.keys()-i.keys(),'only IKE',i.keys()-q.keys())
keep={}
for layer in range(28):
    k=f'model.layers.{layer}.mlp.gate_proj.weight'
    a,b=fp(q[k][:,::64]),fp(i[k][:,::64])
    dist=np.stack([np.sum((a[j:j+len(b)]-b)**2,axis=1) for j in range(65)])
    idx=np.arange(len(b))+dist.argmin(axis=0)
    assert (np.diff(idx)>0).all(), layer
    keep[layer]=idx

stats=collections.defaultdict(lambda:np.zeros(7))
for k,x in i.items():
    if k=='lm_head.weight' and np.array_equal(x,i['model.embed_tokens.weight']):
        print('tied head omitted')
        continue
    y=q[k]
    group='ffn' if x.shape!=y.shape else 'norm' if x.ndim==1 else 'embedding' if 'embed_tokens' in k else 'attention'
    s=np.zeros(7)
    if group=='ffn':
        idx=keep[int(k.split('.')[2])]
        y=y[:,idx] if 'down_proj' in k else y[idx,:]
    assert y.shape==x.shape
    for n in range(0,len(x),1024):
        a,b=fp(y[n:n+1024]),fp(x[n:n+1024])
        d=a-b
        s[:5]+=[a.size,np.count_nonzero(d),np.sum(d*d,dtype='float64'),np.sum(a*a,dtype='float64'),np.sum(abs(d),dtype='float64')]
    s[5:]=[1,bool(s[1])]
    stats[group]+=s
    stats['total']+=s
    print(k,int(s[0]),int(s[1]))
for g,(count,changed,d2,a2,absd,t,tc) in stats.items():
    print('RESULT',g,int(count),int(changed),'percent',100*changed/count,'relative L2',np.sqrt(d2/a2),'MAE',absd/count,'tensors',t,tc)
