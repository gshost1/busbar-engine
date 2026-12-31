#!/bin/bash
# Builds the drafter's test program and compares its drafts with a reference, token for token.
#   spark_test.sh [MODE..]
# MODES are those of layer.sh; dense-test is the AVX-512 code of the drafter in software, for hosts
# without it. Default: native on a host that has AVX-512 BF16, else model, fallback and dense-test.
# The reference is below: tiny drafters with random weights, computed in double precision after
# DeepSeek's inference/model.py. It rounds activations where that rounds them, to BF16 between
# products and to FP8 before the expert matrices. With random weights other roundings are enough
# to change some of the tokens.
# Every case also runs with the tables of the Markov head (BLOOD_MARKOV_TABLE=strip and full), which must not
# change a token or a confidence. With --head check the program compares every bound with its product too.
# BLOOD_SPARK_QUANT=fast4 and fast4_r3 choose other tokens, so they are compared with the reference on drafters
# whose weights they hold exactly, where most tokens have to agree, and with themselves on all: the same tokens
# on any number of lanes, with every head and table, and confidences that are numbers.
# SPARK_FIXTURE: a directory written by make_fixture.py of blood/spark; also compares on that: 24 blocks,
# each followed by a rewind. Its expected.json is not used: that reference leaves out the roundings
# above, which change about one token in eight. The same files go through the reference below.
# SPARK_DRAFT: the real drafter's GGUF; also times drafts of it, with a made-up main model (needs 12 GB).
set -euo pipefail
cd "$(dirname "$0")"
work=${SPARK_WORK:-$(mktemp -d)}
mkdir -p "$work"
[[ -n ${SPARK_WORK:-} ]] || trap 'rm -rf "$work"' EXIT
modes=("$@")
if ((!$#)); then
    modes=(model fallback dense-test)
    if grep -q avx512_vnni /proc/cpuinfo && grep -Eqw "avx512_?vbmi" /proc/cpuinfo && grep -q avx512_bf16 /proc/cpuinfo; then modes=(native); fi
fi

cat >"$work/reference.py" <<'PY'
import struct, math, random, sys
out=sys.argv[1]; seed=int(sys.argv[2]); QUANT=BF=True; KIND=sys.argv[3] if len(sys.argv)>3 else 'plain'
R=random.Random(seed)
L,N,FF,E,TOP,H,HD,RANK,G,OR,WIN=3,64,64,8,3,4,32,48,2,24,8
ROT,V,MK,B,NOISE,HC,TAPS=8,300,16,5,297,4,3
# exact4, exact8: the matrices have only weights that the drafter's 4 bits hold exactly (the routed experts of
# exact4 those of its 3 bits), so --spark-quant should lose next to nothing. exact8 is a file in Q8_0.
if KIND!='plain': RANK,G,MK=64,4,32
def small(n,unit):                  # by 32: whole numbers from -8 to 7, one of them -8, times unit
    v=[max(-8,min(7,round(R.gauss(0,3))))*unit for _ in range(n)]
    for k in range(0,n,32): v[k+R.randrange(32)]=-8*unit
    return v
f32=lambda x: struct.unpack('<f',struct.pack('<f',x))[0]
def tobf(x):
    b=struct.unpack('<I',struct.pack('<f',x))[0]; return ((b+0x7fff+((b>>16)&1))>>16)&0xffff
unbf=lambda h: struct.unpack('<f',struct.pack('<I',h<<16))[0]
T={}
def rnd(name,cols,rows,kind,s,mean=0.0):
    if KIND!='plain' and rows>1 and cols%32==0:
        v=small(cols*rows,2.0**round(math.log2(s/3))); T[name]=(kind,[cols,rows],v); return v
    v=[]
    for _ in range(cols*rows):
        x=R.gauss(mean,s); v.append(unbf(tobf(x)) if kind==30 else f32(x))
    T[name]=(kind,[cols,rows] if rows>1 else [cols],v)
    return v
def e4m3(c):
    e,m=(c>>3)&15,c&7; v=m*2**-9 if e==0 else (8+m)*2.0**(e-10); return -v if c&128 else v
def fp8(name,cols,rows,s):          # like the converter: E4M3 values with one power of two per 32x32 block
    if KIND!='plain': v=small(cols*rows,2.0**-7*s); T[name]=(30,[cols,rows],v); return v
    sc=[2.0**R.randint(-8,-7) for _ in range(rows//32*(cols//32))]
    v=[0.0]*(cols*rows)
    for r in range(rows):
        for c in range(cols):
            v[r*cols+c]=e4m3(R.choice([0,128])|R.randint(80,112))*sc[r//32*(cols//32)+c//32]*s
    assert all(unbf(tobf(x))==x for x in v)
    T[name]=(30,[cols,rows],v); return v
FP4=[0,.5,1,1.5,2,3,4,6]; FP4+= [-x for x in FP4]
def mx(name,cols,rows):
    raw=bytearray(); mats=[]
    if KIND=='exact8':
        mats=[small(cols*rows,2.0**-5) for _ in range(E)]; T[name]=(8,[cols,rows,E],[x for m in mats for x in m]); return mats
    for e in range(E):
        m=[]
        for r in range(rows):
            for k in range(cols//32):
                s=R.randint(121,123)-(0 if KIND=='plain' else 2); c=[R.randrange(16) if KIND=="plain" else R.choice([1,4,7,9,12,15]) for _ in range(32)]
                raw.append(s); raw.extend(c[i]|(c[i+16]<<4) for i in range(16))
                m+= [FP4[x]*2.0**(s-127) for x in c]
        mats.append(m)
    T[name]=(39,[cols,rows,E],bytes(raw)); return mats
W=[]
for l in range(L):
    p=f'blk.{l}.'; w={}
    d=lambda key,name,c,r,k,s,mean=0.0: w.__setitem__(key,(rnd(p+name,c,r,k,s,mean),c,r))
    HW=H*HD
    d('an','attn_norm.weight',N,1,0,.2,1); d('sink','attn_sinks.weight',H,1,0,1)
    d('qa','attn_q_a.weight',N,RANK,30,1/8); d('qan','attn_q_a_norm.weight',RANK,1,0,.2,1)
    d('qb','attn_q_b.weight',RANK,HW,30,1/7); d('kv','attn_kv.weight',N,HD,30,1/8)
    d('kvn','attn_kv_a_norm.weight',HD,1,0,.2,1)
    d('oa','attn_output_a.weight',HW//G,G*OR,30,1/8); d('ob','attn_output_b.weight',G*OR,N,30,1/7)
    for s in('attn','ffn'):
        d(s+'fn',f'hc_{s}_fn.weight',HC*N,24,0,1/16); d(s+'base',f'hc_{s}_base.weight',24,1,0,1); d(s+'scale',f'hc_{s}_scale.weight',3,1,0,.2,1)
    d('gi','ffn_gate_inp.weight',N,E,0,1/8); d('pb','exp_probs_b.bias',E,1,0,.1); d('fn','ffn_norm.weight',N,1,0,.2,1)
    w['e']=[mx(p+'ffn_gate_exps.weight',N,FF),mx(p+'ffn_down_exps.weight',FF,N),mx(p+'ffn_up_exps.weight',N,FF)]
    w['s']=[fp8(p+'ffn_gate_shexp.weight',N,FF,1),fp8(p+'ffn_down_shexp.weight',FF,N,1),fp8(p+'ffn_up_shexp.weight',N,FF,1)]
    W.append(w)
fc=rnd('fc.weight',TAPS*N,N,30,1/14); en=rnd('enc.output_norm.weight',N,1,0,.2,1)
w1=rnd('markov_w1.weight',MK,V,30,1); w2=rnd('markov_w2.weight',MK,V,30,.3)
cp=rnd('conf_proj.weight',N+MK,1,0,.01); on=rnd('output_norm.weight',N,1,0,.2,1)
T['conf_proj.weight']=(0,[N+MK,1],cp)
draft=T; T={}
if KIND=='exact8': draft={n:(8 if len(d)>1 and d[1]>1 and d[0]%32==0 else k,d,v) for n,(k,d,v) in draft.items()}
def q8(v):
    b=bytearray()
    for k in range(0,len(v),32):
        s=max(map(abs,v[k:k+32]))/8; b+=struct.pack('<e32b',s,*[int(x/s) for x in v[k:k+32]])
    return b
emb=rnd('token_embd.weight',N,V,30,1); head=rnd('output.weight',N,V,30,.3)
def gguf(path,kv,ts):
    s=lambda x: struct.pack('<Q',len(x))+x.encode()
    b=bytearray(b'GGUF'+struct.pack('<IQQ',3,len(ts),len(kv)))
    for k,(t,v) in kv.items():
        b+=s(k)
        if t=='u': b+=struct.pack('<II',4,v)
        elif t=='f': b+=struct.pack('<If',6,v)
        elif t=='b': b+=struct.pack('<IB',7,v)
        elif t=='s': b+=struct.pack('<I',8)+s(v)
        elif t=='U': b+=struct.pack('<IIQ',9,4,len(v))+struct.pack(f'<{len(v)}I',*v)
        elif t=='F': b+=struct.pack('<IIQ',9,6,len(v))+struct.pack(f'<{len(v)}f',*v)
    data=bytearray()
    for n,(k,dims,v) in ts.items():
        data+=bytes(-len(data)%32)
        b+=s(n)+struct.pack('<I',len(dims))+struct.pack(f'<{len(dims)}Q',*dims)+struct.pack('<IQ',k,len(data))
        data+= v if k==39 else q8(v) if k==8 else struct.pack(f'<{len(v)}f',*v) if k==0 else struct.pack(f'<{len(v)}H',*[tobf(x) for x in v])
    b+=bytes(-len(b)%32); open(path,'wb').write(b+data)
D='dflash.'
gguf(out+'/draft.gguf',{'general.architecture':('s','dflash'),'tokenizer.ggml.mask_token_id':('u',NOISE),**{D+k:v for k,v in {
 'block_count':('u',L),'embedding_length':('u',N),'expert_feed_forward_length':('u',FF),'expert_count':('u',E),'expert_used_count':('u',TOP),
 'attention.head_count':('u',H),'attention.key_length':('u',HD),'attention.q_lora_rank':('u',RANK),'attention.output_group_count':('u',G),
 'attention.output_lora_rank':('u',OR),'attention.sliding_window':('u',WIN),'attention.layer_norm_rms_epsilon':('f',1e-20),
 'hyper_connection.count':('u',4),'hyper_connection.sinkhorn_iterations':('u',20),'hyper_connection.epsilon':('f',1e-6),'hyper_connection.single_pass':('b',1),
 'rope.dimension_count':('u',ROT),'rope.freq_base':('f',10000.0),'expert_weights_scale':('f',1.5),'block_size':('u',B),'sample_from_anchor':('b',1),
 'target_layers':('U',[37,38,39]),'swiglu_clamp_exp':('F',[10.0]*L),'swiglu_clamp_shexp':('F',[10.0]*L)}.items()}},draft)
gguf(out+'/main.gguf',{'general.architecture':('s','stand-in')},T)

# ---- the reference ----
def mul(m,x,cols,rows,first=0): return [sum(map(float.__mul__,m[r*cols:(r+1)*cols],x)) for r in range(first,first+rows)]
def rms(x,w=None):
    k=1/math.sqrt(sum(v*v for v in x)/len(x)+1e-20); return [v*k*(w[i] if w else 1) for i,v in enumerate(x)]
def rope(x,pos,inv=False):
    x=list(x); o=len(x)-ROT
    for k in range(ROT//2):
        a=pos*10000.0**(-2*k/ROT); c,s=math.cos(a),math.sin(a); s=-s if inv else s
        p,q=x[o+2*k],x[o+2*k+1]; x[o+2*k],x[o+2*k+1]=p*c-q*s,p*s+q*c
    return x
sig=lambda v:1/(1+math.exp(-v))
def bf(x): return [unbf(tobf(v)) for v in x] if BF else x
def hf(x): return [struct.unpack('<e',struct.pack('<e',v))[0] for v in x] if BF else x
def quant(x):
    if not QUANT: return x
    y=[]
    for k in range(0,len(x),32):
        b=x[k:k+32]; s=2.0**math.ceil(math.log2(max(1e-4,max(map(abs,b)))/448))
        for v in b:
            v/=s; a=abs(v); e=max(-6,math.floor(math.log2(a))) if a else -6
            y.append(math.copysign(round(a/2.0**(e-3))*2.0**(e-3),v)*s)
    return y
def mixes(w,s,x):
    m=mul(w[s+'fn'][0],[v for st in rms_flat(x) for v in st],HC*N,24); b=w[s+'base'][0]; k=w[s+'scale'][0]
    pre=[sig(m[j]*k[0]+b[j])+1e-6 for j in range(4)]; post=[2*sig(m[4+j]*k[1]+b[4+j]) for j in range(4)]
    C=[[m[8+4*j+i]*k[2]+b[8+4*j+i] for i in range(4)] for j in range(4)]
    for j in range(4):
        t=max(C[j]); z=[math.exp(v-t) for v in C[j]]; C[j]=[v/sum(z)+1e-6 for v in z]
    def col():
        for i in range(4):
            z=sum(C[j][i] for j in range(4))+1e-6
            for j in range(4): C[j][i]/=z
    col()
    for _ in range(19):
        for j in range(4): z=sum(C[j])+1e-6; C[j]=[v/z for v in C[j]]
        col()
    return pre,post,C
def rms_flat(x):
    k=1/math.sqrt(sum(v*v for s in x for v in s)/(HC*N)+1e-20); return [[v*k for v in s] for s in x]
pre_of=lambda x,p:[sum(p[s]*x[s][i] for s in range(4)) for i in range(N)]
post_of=lambda y,x,p,C:[[p[k]*y[i]+sum(C[j][k]*x[j][i] for j in range(4)) for i in range(N)] for k in range(4)]
def expert(g,d,u,x,w):
    x=quant(x); a=bf(mul(g,x,N,FF)); b=bf(mul(u,x,N,FF))
    h=[]
    for p,q in zip(a,b):
        p=min(p,10.0); q=max(-10.0,min(10.0,q)); h.append(p*sig(p)*q*w)
    return bf(mul(d,quant(bf(h)),FF,N))
margins=[]
def propose(states,token,pos):
    mains=[]
    for p in range(max(0,pos-WIN),pos): mains.append((p,bf(rms(mul(fc,states[p],TAPS*N,N),en))))
    ids=[token]+[NOISE]*(B-1)
    x=[[emb[t*N:(t+1)*N] for _ in range(4)] for t in ids]; pre=[[1,0,0,0]]*B
    for w in W:
        kv=[hf(rope(rms(mul(w['kv'][0],m,N,HD),w['kvn'][0]),p)) for p,m in mains]
        z=[bf(rms(pre_of(x[t],pre[t]),w['an'][0])) for t in range(B)]
        kv+=[hf(rope(rms(mul(w['kv'][0],z[t],N,HD),w['kvn'][0]),pos+t)) for t in range(B)]
        new=[]; npre=[]
        for t in range(B):
            qr=rms(mul(w['qa'][0],z[t],N,RANK),w['qan'][0]); qr=bf(qr); o=[]
            for h in range(H):
                q=rope(mul(w['qb'][0],qr,RANK,HD,h*HD),pos+t)
                s=[sum(map(float.__mul__,q,k))*HD**-.5 for k in kv]; k0=w['sink'][0][h]; t0=max(s+[k0])
                e=[math.exp(v-t0) for v in s]; tot=sum(e)+math.exp(k0-t0)
                o+=rope([sum(e[j]*kv[j][i] for j in range(len(kv)))/tot for i in range(HD)],pos+t,True)
            gw=H*HD//G; a=[]; o=bf(o)
            for g in range(G): a+=mul(w['oa'][0],o[g*gw:(g+1)*gw],gw,OR,g*OR)
            y=mul(w['ob'][0],bf(a),G*OR,N)
            p,po,C=mixes(w,'attn',x[t]); r=post_of(y,x[t],po,C)
            f=bf(rms(pre_of(r,p),w['fn'][0]))
            sc=[math.sqrt(math.log1p(math.exp(v))) for v in mul(w['gi'][0],f,N,E)]
            top=sorted(range(E),key=lambda e:-(sc[e]+w['pb'][0][e]))[:TOP]; tot=sum(sc[e] for e in top)
            y=expert(*w['s'],f,1.0)
            for e in top: y=[a+b for a,b in zip(y,expert(*[m[e] for m in w['e']],f,sc[e]/tot*1.5))]
            p,po,C=mixes(w,'ffn',r); new.append(post_of(y,r,po,C)); npre.append(p)
        x,pre=new,npre
    prev=token; got=[]; conf=[]
    for t in range(B):
        c=pre_of(x[t],pre[t]); e=w1[prev*MK:(prev+1)*MK]
        lg=[a+b for a,b in zip(mul(head,bf(rms(c,on)),N,V),mul(w2,e,MK,V))]
        conf.append(sig(sum(map(float.__mul__,cp,c+e))))
        o=sorted(lg); margins.append(o[-1]-o[-2]); prev=lg.index(o[-1]); got.append(prev)
    return got,conf
pool=[[unbf(tobf(R.gauss(0,1))) for _ in range(TAPS*N)] for _ in range(60)]
open(out+'/states.bin','wb').write(b''.join(struct.pack(f'<{TAPS*N}H',*[tobf(v) for v in s]) for s in pool))
st={}; lines=[]; nxt=0
def observe(pos,nt):
    global nxt
    lines.append(f'observe {pos} {nt} {nxt}')
    for i in range(nt): st[pos+i]=pool[nxt+i]
    nxt+=nt
def prop(pos,n=5):
    t=R.randrange(V-5); g,c=propose(st,t,pos)
    lines.append(f'propose {t} {pos} {n} '+' '.join(map(str,g[:n]))+' '+' '.join(f'{v:.6f}' for v in c[:n]))
prop(0); observe(0,3); prop(3); observe(3,1); prop(4,2)
observe(4,9); prop(13); prop(13); prop(13,1)
lines.append('rewind 10'); prop(10)                       # guesses 10..12 refused
observe(10,2); prop(12)                                   # other text there
observe(11,1); prop(12)                                   # observe over what is there
observe(12,20); prop(32)                                  # more than the ring holds
lines.append('rewind 0'); observe(0,6); prop(6,3)         # new text
prop(6,4)
open(out+'/cases','w').write('\n'.join(lines)+'\n')
PY
cat >"$work/fixture.py" <<'PY'
# The reference of reference.py on the files of SPARK_FIXTURE.
import json,math,struct,sys
src=open(sys.argv[1]).read(); fx,out=sys.argv[2:4]
b=open(fx+'/dspark.gguf','rb').read()
def gguf(b):
    p=[4]
    def u(f):
        v=struct.unpack_from('<'+f,b,p[0]); p[0]+=struct.calcsize('<'+f); return v[0]
    def s():
        n=u('Q'); v=b[p[0]:p[0]+n].decode(); p[0]+=n; return v
    def val(t): return {4:lambda:u('I'),5:lambda:u('i'),6:lambda:u('f'),7:lambda:u('B'),8:s}[t]() if t!=9 else (lambda e,n:[val(e) for _ in range(n)])(u('I'),u('Q'))
    u('I'); nt=u('Q'); nk=u('Q'); kv={}
    for _ in range(nk): k=s(); kv[k]=val(u('I'))
    ts={}
    for _ in range(nt): n=s(); d=[u('Q') for _ in range(u('I'))]; ts[n]=(d,u('I'),u('Q'))
    o=(p[0]+31)//32*32; return kv,ts,o
kv,ts,o=gguf(b); mb=open(fx+'/main_io.gguf','rb').read(); _,mt,mo=gguf(mb)
FP4=[0,.5,1,1.5,2,3,4,6]; FP4+=[-x for x in FP4]
def load(b,ts,o,n):
    d,k,at=ts[n]; c=1
    for x in d: c*=x
    if k==0: return list(struct.unpack_from(f'<{c}f',b,o+at))
    if k==30: return [struct.unpack('<f',struct.pack('<I',h<<16))[0] for h in struct.unpack_from(f'<{c}H',b,o+at)]
    v=[]
    for i in range(c//32):
        q=b[o+at+17*i:o+at+17*i+17]; m=2.0**(q[0]-127); v+=[FP4[x&15]*m for x in q[1:]]+[FP4[x>>4]*m for x in q[1:]]
    return v
g=lambda k:kv['dflash.'+k]
L,N,FF,E,TOP,H,HD=g('block_count'),g('embedding_length'),g('expert_feed_forward_length'),g('expert_count'),g('expert_used_count'),g('attention.head_count'),g('attention.key_length')
RANK,G,OR,WIN,ROT=g('attention.q_lora_rank'),g('attention.output_group_count'),g('attention.output_lora_rank'),g('attention.sliding_window'),g('rope.dimension_count')
NOISE=kv['tokenizer.ggml.mask_token_id']; MK,V=ts['markov_w1.weight'][0]; B,HC,TAPS=5,4,3
QUANT=BF=True
t=lambda n:load(b,ts,o,n); W=[]
for l in range(L):
    p=f'blk.{l}.'; w={k:(t(p+n),) for k,n in dict(an='attn_norm.weight',sink='attn_sinks.weight',qa='attn_q_a.weight',qan='attn_q_a_norm.weight',qb='attn_q_b.weight',kv='attn_kv.weight',kvn='attn_kv_a_norm.weight',oa='attn_output_a.weight',ob='attn_output_b.weight',attnfn='hc_attn_fn.weight',attnbase='hc_attn_base.weight',attnscale='hc_attn_scale.weight',ffnfn='hc_ffn_fn.weight',ffnbase='hc_ffn_base.weight',ffnscale='hc_ffn_scale.weight',gi='ffn_gate_inp.weight',pb='exp_probs_b.bias',fn='ffn_norm.weight').items()}
    ex=lambda n:[(lambda v:[v[e*N*FF:(e+1)*N*FF] for e in range(E)])(t(p+n))][0]
    w['e']=[ex(f'ffn_{x}_exps.weight') for x in('gate','down','up')]; w['s']=[t(p+f'ffn_{x}_shexp.weight') for x in('gate','down','up')]; W.append(w)
fc=t('fc.weight'); en=t('enc.output_norm.weight'); w1=t('markov_w1.weight'); w2=t('markov_w2.weight'); cp=t('conf_proj.weight'); on=t('output_norm.weight')
emb=load(mb,mt,mo,'token_embd.weight'); head=load(mb,mt,mo,'output.weight')
def tobf(x):
    v=struct.unpack('<I',struct.pack('<f',x))[0]; return ((v+0x7fff+((v>>16)&1))>>16)&0xffff
unbf=lambda h: struct.unpack('<f',struct.pack('<I',h<<16))[0]
body=src[src.index('# ---- the reference ----'):src.index('pool=[[')]; exec(body)
s=json.load(open(fx+'/scenario.json')); X,K,Y,Z=s['taps_shape']   # [token][layer][stream][value], FP32
f=struct.unpack(f'<{X*K*Y*Z}f',open(fx+'/taps.bin','rb').read())
pool=[[tobf(sum(f[((x*K+k)*Y+y)*Z+i] for y in range(Y))/Y) for k in range(K) for i in range(Z)] for x in range(X)]
open(out+'/states.bin','wb').write(b''.join(struct.pack(f'<{K*Z}H',*p) for p in pool))
st={}; lines=[]
def observe(pos,ids):
    assert ids==list(range(ids[0],ids[0]+len(ids))); lines.append(f'observe {pos} {len(ids)} {ids[0]}')
    for i,x in enumerate(ids): st[pos+i]=[unbf(h) for h in pool[x]]
observe(0,s['prefill_tap_indices'])
for k in s['blocks']:
    p=k['pos0']; got,c=propose(st,k['anchor_token'],p)
    lines.append(f"propose {k['anchor_token']} {p} 5 "+' '.join(map(str,got))+' '+' '.join(f'{v:.6f}' for v in c))
    observe(p,k['confirmed_tap_indices']+k['rejected_tap_indices']); lines.append(f"rewind {p+len(k['confirmed_tap_indices'])}")
open(out+'/cases','w').write('\n'.join(lines)+'\n')
PY
cat >"$work/quant.py" <<'PY'
# quant.py first DIR OUTPUT: writes DIR/quant-I, the cases of DIR with the tokens in OUTPUT, and as confidences 5
#   for guess I and 0 for the others. The program is then off by 4 to 5 if it has a number from 0 to 1 there.
# quant.py finite OUTPUT DIR I: whether it was
# quant.py near DIR OUTPUT: whether the tokens in OUTPUT are nearly those of DIR/cases
import re,sys
def drafts(path):
    got=[(m[1].split(),float(m[2])) for m in re.finditer(r'position \d+:([ \d]*) \(confidence off by at most (\S+)\)',open(path).read())]
    assert got and len(got)%2==0,'no drafts'
    return got
def cases(d): return [l.split() for l in open(d+'/cases')]
what,a,b=sys.argv[1:4]
if what=='first':
    got=drafts(b); half=len(got)//2             # once for each way to meet
    assert got[:half]==got[half:],'other tokens at the tree'
    for i in range(5):
        left=iter(got); out=[]
        for l in cases(a):
            if l[0]=='propose':
                t=next(left)[0]; assert len(t)==int(l[3])
                l=l[:4]+t+['5' if k==i else '0' for k in range(len(t))]
            out.append(' '.join(l))
        open(f'{a}/quant-{i}','w').write('\n'.join(out)+'\n')
elif what=='finite':
    i=int(sys.argv[4]); got=drafts(a)
    bad=[(t,o) for t,o in got if not (4<=o<=5 if len(t)>i else 0<=o<=1)]
    if bad: sys.exit(f'guess {i}: no confidence from 0 to 1: {bad}')
else:
    # A guess counts if those before it agree, as it follows from them.
    refs=[l for l in cases(a) if l[0]=='propose']; got=drafts(b); same=n=0; off=[]
    for (t,o),l in zip(got,refs):
        r=l[4:4+int(l[3])]
        for x,y in zip(t,r):
            n+=1
            if x!=y: break
            same+=1
        if t==r: off.append(o)
    mean=sum(off)/max(1,len(off))
    print(f'{same} of {n} guesses as the reference, confidences off by {mean:.4f} on average')
    if same<0.8*n or not mean<0.02: sys.exit(1)
PY
seeds="1 2 3 exact4"
if [[ -n ${SPARK_FIXTURE:-} ]]; then
    mkdir -p "$work/fixture"
    cp "$SPARK_FIXTURE/main_io.gguf" "$work/fixture/main.gguf"
    cp "$SPARK_FIXTURE/dspark.gguf" "$work/fixture/draft.gguf"
fi
for s in $seeds exact8; do
    mkdir -p "$work/$s"
    case $s in exact4) as=(4 exact4) ;; exact8) as=(5 exact8) ;; *) as=("$s" plain) ;; esac
    python3 -I "$work/reference.py" "$work/$s" "${as[@]}" &
done
if [[ -n ${SPARK_FIXTURE:-} ]]; then
    python3 -I "$work/fixture.py" "$work/reference.py" "$SPARK_FIXTURE" "$work/fixture" & seeds+=" fixture"
fi
for mode in "${modes[@]}"; do LAYER_ENTRY=ds.spark_test.main LAYER_OUT="$work/spark-$mode" ./layer.sh "$mode"; done
wait
bad=0
for mode in "${modes[@]}"; do
  for head in full short check; do
   for table in off strip full; do
    for lanes in 1 4 8; do
        for s in $seeds; do
            d=$work/$s
            # The fixture is more sensitive: rotary angles rounded to FP32, as DeepSeek has them, move the
            # confidences of the reference itself by up to 0.054 there, and change one of its 24 drafts.
            limit=0.03; [[ $s != fixture ]] || limit=0.06
            [[ -s $d/cases ]] || { echo "no reference drafts for seed $s" >&2; exit 2; }
            if BLOOD_MARKOV_TABLE=$table BLOOD_HEAD=$head BLOOD_THREADS=$lanes timeout 120 "$work/spark-$mode" cases "$d"/{main,draft}.gguf "$d"/{states.bin,cases} 6 $limit >"$d/out" 2>&1; then
                echo "ok    $mode, head $head, table $table, drafter $s: $(tail -n 1 "$d/out")"
            else
                echo "WRONG $mode, head $head, table $table, drafter $s, $lanes lanes"; sed 's/^/      /' "$d/out"; bad=1
            fi
            # All but the counts of rows read: the tokens, and how far off the confidences are, to the last digit.
            grep '^ok   \|^WRONG' "$d/out" >"$d/drafts-$table" || { echo "WRONG $mode: no drafts"; bad=1; }
            cmp "$d/drafts-off" "$d/drafts-$table" || { echo "WRONG $mode, head $head, drafter $s, $lanes lanes: table $table changes a draft"; bad=1; }
        done
    done
   done
  done
done
# Drafts of drafter $s with BLOOD_SPARK_QUANT=$quant.  try LANES HEAD TABLE CASES LIMIT
try() {
    BLOOD_SPARK_QUANT=$quant BLOOD_THREADS=$1 BLOOD_HEAD=$2 BLOOD_MARKOV_TABLE=$3 \
        timeout 120 "$work/spark-$mode" cases "$d"/{main,draft}.gguf "$d/states.bin" "$4" 6 "$5" >"$d/out" 2>&1
}
wrong() { echo "WRONG $mode, $quant, drafter $s: $1"; sed 's/^/      /' "$d/out"; bad=1; }
for mode in "${modes[@]}"; do
    # layer.sh emulates fast experts in model and dense-test. Only native probes the host.
    fast=true
    case $mode in
        fallback) fast=false ;;
        native) grep -Eqw "avx512_?vbmi" /proc/cpuinfo && grep -q avx512_vnni /proc/cpuinfo || fast=false ;;
    esac
    for quant in bf16 fast4 fast4_r3; do
        for s in $seeds exact8; do
            [[ $quant != bf16 || $s == exact8 ]] || continue       # done above
            d=$work/$s
            if ! "$fast"; then
                if try 1 full off "$d/cases" 0.03 || ! grep -q 'bad model: .*AVX-512' "$d/out"; then wrong "not refused"
                else echo "ok    $mode, $quant, drafter $s: refused, $(grep -o 'bad model: .*' "$d/out")"; fi
                continue
            fi
            try 1 full off "$d/cases" 0.03 || true                  # as the tokens differ
            cp "$d/out" "$d/first"
            if ! python3 -I "$work/quant.py" first "$d" "$d/first"; then wrong "no drafts"; continue; fi
            near=
            if [[ $s == exact? ]]; then near=$(python3 -I "$work/quant.py" near "$d" "$d/first") || wrong "far from the reference: $near"; fi
            fine=1
            for i in 0 1 2 3 4; do
                try 4 full off "$d/quant-$i" 5.0001 && python3 -I "$work/quant.py" finite "$d/out" "$d" $i || { wrong "guess $i"; fine=0; }
            done
            for how in "8 full off" "4 full strip" "4 full full" "4 short off" "4 short strip" "4 short full" "1 check strip" "4 check full"; do
                try $how "$d/quant-0" 5.0001 || { wrong "other tokens with lanes, head, table $how"; fine=0; }
            done
            ((!fine)) || echo "ok    $mode, $quant, drafter $s: 14 runs alike${near:+; $near}"
        done
    done
done
if [[ -n ${SPARK_DRAFT:-} ]]; then "$work/spark-${modes[0]}" time "$SPARK_DRAFT" "${SPARK_ROUNDS:-3}" "${SPARK_POSITION:-200}" "${SPARK_GUESSES:-5}" || bad=1; fi
exit $bad
