"""Independent exact research verifier for the Bell (2,2,4,4) facet classes.

Completeness follows from the finite check plus the NS ascent argument in
README.md. This program deliberately uses no network or computational binaries.
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product, permutations
from math import gcd, lcm, isqrt
from time import monotonic
import json
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np

def bitcount(a):
    try:
        return np.bitwise_count(a)
    except AttributeError:
        a = a - ((a >> 1) & np.uint64(0x5555555555555555))
        a = (a & np.uint64(0x3333333333333333)) + ((a >> 2) & np.uint64(0x3333333333333333))
        return (((a + (a >> 4)) & np.uint64(0x0f0f0f0f0f0f0f0f))*np.uint64(0x0101010101010101)) >> 56


PERMS = tuple(permutations(range(4)))
AXES = tuple(p for p in permutations(range(4))
             if {frozenset(p[:2]),frozenset(p[2:])} == {frozenset((0,1)),frozenset((2,3))})
P = 1000003
D = np.array(list(product(range(4),repeat=4)), dtype=np.int64)
# [1 | one-body marginals excluding default | reduced joint marginals]
CG = np.array([np.ones(len(D),dtype=np.int64)] +
              [(D[:,i] == a).astype(np.int64) for i in range(4) for a in range(3)] +
              [((D[:,i] == a) & (D[:,j] == b)).astype(np.int64)
               for i in range(2) for j in range(2,4) for a in range(3) for b in range(3)]).T




def rank_mod(a):
    a=np.array(a,copy=True)
    rank=0
    for j in range(a.shape[1]):
        z=np.nonzero(a[rank:,j])[0]
        if z.size==0: continue
        i=rank+int(z[0]); a[[rank,i]]=a[[i,rank]]
        # mod P; products stay below 10^13.
        factor=(a[rank+1:,j]*pow(int(a[rank,j]),-1,P))%P
        a[rank+1:,j:]=(a[rank+1:,j:] - factor[:,None]*a[rank,j:])%P
        rank+=1
        if rank==a.shape[0]:break
    return rank

def fingerprints(x):
    ret={}
    for n in [1,2]:
        for axes in combinations(range(4),n):
            a=x.transpose(axes+tuple(i for i in range(4) if i not in axes))
            s=np.sort(a.reshape((4,)*n+(4**(4-n),)),axis=-1)
            ret[axes]=s
    return ret

def aut_fixed(x):
    fx=fingerprints(x)
    count=0
    for ax in AXES:
        y=x.transpose(ax)
        fy=fingerprints(y)
        # Maps labels of x to labels of y. Pair-word fingerprints are invariants.
        pa=[]
        for i in range(4):
            pa.append([p for p in PERMS if np.array_equal(fx[i,],fy[i,][list(p)])])
        if not all(pa):continue
        stacked=[]
        def visit(i):
            nonlocal count
            if i==4:
                if np.array_equal(x,y[np.ix_(*stacked)]): count+=1
                return
            for p in pa[i]:
                if all(np.array_equal(fx[j,i],fy[j,i][np.ix_(stacked[j],p)]) for j in range(i)):
                    stacked.append(p);visit(i+1);stacked.pop()
        visit(0)
    return count

def equiv(x,y):
    fy0=fingerprints(y); fx=fingerprints(x)
    for ax in AXES:
        t=y.transpose(ax); fy=fingerprints(t); pa=[]
        for i in range(4):
            pa.append([p for p in PERMS if np.array_equal(fx[i,],fy[i,][list(p)])])
        if not all(pa):continue
        stack=[]
        def visit(i):
            if i==4:return np.array_equal(x,t[np.ix_(*stack)])
            for p in pa[i]:
                if all(np.array_equal(fx[j,i],fy[j,i][np.ix_(stack[j],p)]) for j in range(i)):
                    stack.append(p)
                    if visit(i+1):return True
                    stack.pop()
            return False
        if visit(0):return True
    return False

# A seed support form and rational primal convex combination for each
# of the three canonical nonlocal no-signalling vertices. These were
# derived by solving the radial-support linear programs on the deterministic
# vertex matrix. The verifier uses exact rational feasibility only; no solver
# library needed. No external facet list or inequality table is input.
SEEDS = [(2, '3/7', {'0': '1/28', '1': '1/28', '2': '1/28', '3': '1/28', '17': '1/28', '21': '1/28', '25': '1/28', '29': '1/28', '33': '1/28', '49': '1/28', '64': '1/28', '68': '1/28', '72': '1/28', '76': '1/28', '84': '1/28', '85': '1/28', '86': '1/28', '87': '1/28', '100': '1/28', '116': '1/28', '128': '1/28', '149': '1/28', '186': '1/28', '191': '1/28', '192': '1/28', '213': '1/28', '234': '1/28', '239': '1/28'}, [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0]), (3, '15/31', {'0': '1/31', '2': '1/31', '3': '1/31', '18': '1/31', '21': '1/31', '34': '1/31', '42': '1/31', '46': '1/31', '50': '1/31', '64': '1/31', '68': '1/31', '76': '1/31', '84': '1/31', '85': '1/31', '87': '1/31', '102': '1/31', '104': '1/31', '116': '1/31', '129': '1/31', '136': '1/31', '149': '1/31', '153': '1/31', '157': '1/31', '169': '1/31', '170': '1/31', '171': '1/31', '185': '1/31', '192': '1/31', '213': '1/31', '234': '1/31', '255': '1/31'}, [0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, -1, 0, 0, 0, 0, 0, -1, 0, -1, 1, 0, 0, 0, 0, 0, 0, -1, 0, -1, 0, -1, 0, 0, 0, 0, 0, -1, -1, 0, 0, 0, 0, 0, 0, 1, 0]), (4, '1/2', {'0': '1/32', '3': '1/32', '19': '1/32', '21': '1/32', '34': '1/32', '51': '1/32', '59': '1/32', '63': '1/32', '64': '1/32', '68': '1/32', '84': '1/32', '85': '1/32', '102': '1/32', '104': '1/32', '119': '1/32', '124': '1/32', '129': '1/32', '136': '1/32', '149': '1/32', '153': '1/32', '169': '1/32', '170': '1/32', '171': '1/32', '189': '1/32', '194': '1/32', '204': '1/32', '213': '1/32', '222': '1/32', '234': '1/32', '238': '1/32', '254': '1/32', '255': '1/32'}, [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, 0, -1, -1, 0, 0, -1, 1, 1, 1, 0, 1, 1, 0, 0, 1, -1, 0, 0, -1, -1, 0, -1, -1, -1, -1, -1, -1, 0, -1, -1, 0, 0, -1])]

REPRESENTATIVES = []

def parse():
    return REPRESENTATIVES

def discover(slack):
    s=np.asarray(slack,dtype=np.int64).reshape(256)
    assert int(s.min())==0 and int(s.max())>0 and gcd(*map(int,s))==1
    assert rank_mod(CG[s==0])==48
    i=len(REPRESENTATIVES)
    REPRESENTATIVES.append(s.reshape((4,)*4).copy())
    return i

ORIGIN = [Q(1)]+[Q(1,4)]*12+[Q(1,16)]*36

def pr(k):
    a=[Q(1)]+[Q(a<k,k) for i in range(4) for a in range(3)]
    for i in range(2):
        for j in range(2):
            for x in range(3):
                for y in range(3):
                    a.append(Q(x<k and y<k and x==(y+(i==0 and j==1))%k,k))
    return a

def verify(cert):
    reps=parse()
    for k,name,t,lambdas,h in cert:
        x=pr(k); t=Q(t)
        lam={int(i):Q(z) for i,z in lambdas.items()}
        assert 0<t<1 and all(0<=i<256 and z>0 for i,z in lam.items())
        assert len(h)==49 and any(z!=0 for z in h)
        h=list(map(int,h))
        q=[o+t*(b-o) for o,b in zip(ORIGIN,x)]
        for j in range(49):
            assert sum(v*int(CG[i,j]) for i,v in lam.items())==q[j]
        s=np.array([sum(int(r)*u for r,u in zip(v,h)) for v in CG],dtype=np.int64)
        assert min(s)==0 and rank_mod(CG[s==0])==48
        assert sum(z*u for z,u in zip(q,h))==0 and sum(z*u for z,u in zip(ORIGIN,h))>0
        assert equiv(s.reshape((4,)*4), reps[name])
        print(f'PR{k}: t={t}, known facet {name}, {len(lam)} deterministic weights verified')
    assert sorted(z[0] for z in cert)==[2,3,4]

def columns(a):
    rank=0;a=a.copy()
    out=[]
    for j in range(a.shape[1]):
        nz=np.nonzero(a[rank:,j])[0]
        if nz.size==0: continue
        i=rank+int(nz[0]); a[[rank,i]]=a[[i,rank]]
        fac=(a[rank+1:,j]*pow(int(a[rank,j]),-1,P))%P
        a[rank+1:,j:] = (a[rank+1:,j:] - fac[:,None]*a[rank,j:])%P
        rank+=1;out.append(j)
        if rank==a.shape[0]:break
    return out

def autos(x):
    fx=fingerprints(x)
    for ax in AXES:
        y=x.transpose(ax);fy=fingerprints(y)
        pa=[[p for p in PERMS if np.array_equal(fx[i,],fy[i,][list(p)])] for i in range(4)]
        stack=[]
        def visit(i):
            if i==4:
                if np.array_equal(x,y[np.ix_(*stack)]):
                    inv=np.argsort(ax)
                    yield np.ravel_multi_index(tuple(np.array(stack[j])[D[:,j]] for j in inv),(4,)*4)
                return
            for p in pa[i]:
                if all(np.array_equal(fx[j,i],fy[j,i][np.ix_(stack[j],p)]) for j in range(i)):
                    stack.append(p);yield from visit(i+1);stack.pop()
        yield from visit(0)

def generators(autos):
    ident=bytes(range(256))
    group={ident};gens=[]
    for w in autos:
        w=bytes(w.astype(np.uint8))
        if w in group:continue
        gens.append(w)
        d=list(group)
        for q in d:
            for p in gens:
                t=q.translate(p)
                if t not in group:group.add(t);d.append(t)
    return gens,len(group)

def table(p):
    z=[]
    for i in range(32):
        ts=[0]*256
        for x in range(1,256):
            b=x&-x;ts[x]=ts[x^b]|(1<<p[8*i+(b.bit_length()-1)])
        z.append(ts)
    return z

def bm(b):
    return int.from_bytes(np.packbits(b,bitorder='little').tobytes(),'little')

def perm_mask(m,ts):
    out=0
    for r,j in zip(ts,m.to_bytes(32,'little')):
        out |= r[j]
    return out

def classify(i,rr,verbose=True,record=None):
    fs=parse(); f=fs[i].ravel(); rows=CG[:,columns(CG[f==0])]
    gen,sz=generators(autos(fs[i])); tables=[table(p) for p in gen]
    rr=np.asarray(rr,dtype=np.int64)
    assert rr.ndim==2 and rr.shape[1]==48 and int(np.max(np.abs(rr)))<2**40
    sdict={}
    for k in range(0,len(rr),4096):
        sl=rr[k:k+4096]@rows.T
        assert sl[:,f==0].min()>=0
        m=np.packbits((sl==0)&(f==0),axis=1,bitorder='little')
        for l,r in enumerate(m):
            b=int.from_bytes(r.tobytes(),'little')
            assert b not in sdict
            sdict[b]=k+l
    hmap={}
    for j,s in enumerate(fs):
        hmap.setdefault(tuple(sorted(Counter(s.ravel()).items())),[]).append(j)
    orig=len(sdict); c=Counter();norb=0; reverse_pos=[]
    while sdict:
        m,j=sdict.popitem();v=rows@rr[j]
        t=(v==0)&(f==0)
        assert rank_mod(CG[t])==47
        assert m==bm(t)
        b=min(Q(int(x),int(y)) for x,y in zip(v,f) if y>0)
        z=v*b.denominator-f*b.numerator
        assert z.min()==0 and rank_mod(CG[z==0])==48
        z//=(gcd(*map(int,z)))
        h=tuple(sorted(Counter(z).items()))
        matches=[j for j in hmap.get(h,[]) if equiv(z.reshape((4,)*4),fs[j])]
        if not matches and record is not None:
            jnew=record(z)
            assert jnew==len(fs)-1 and np.array_equal(fs[jnew].ravel(),z)
            hmap.setdefault(h,[]).append(jnew)
            matches=[jnew]
            print(f'Discovered representative {jnew} from {i}',flush=True)
        if len(matches)!=1:
            print('unclassified',i,j,h,flush=True)
            raise ValueError('not found in known orbit')
        visited={m}; d=[m]
        for q in d:
            for p in tables:
                u=perm_mask(q,p)
                if u in visited:continue
                assert u in sdict, (i,"missing entire symmetry orbit",m,u)
                del sdict[u];visited.add(u);d.append(u)
        c[matches[0]]+=len(d);norb+=1
        if matches[0]==0:reverse_pos.append((positivity_relabel(z,fs[i]),len(d)))
    if verbose: print(f'facet {i}: {orig} ridges, {norb} stabilizer orbits; |G_F|={sz}, class counts: {dict(sorted(c.items()))}',flush=True)
    return orig,norb,dict(sorted(c.items())),reverse_pos

def prep(i,mode='lex'):
    f=parse()[i]
    ids=np.flatnonzero(f.ravel()==0)
    original=CG[ids][:,columns(CG[ids])]
    if mode=='reverse':o=np.arange(len(ids))[::-1]
    elif mode=='lex':o=np.array(sorted(range(len(ids)),key=lambda k:tuple(original[k])),dtype=np.int64)
    elif mode=='dlex':o=np.arange(len(ids))
    elif mode.startswith('block'):
        f=parse()[i]; g=[]
        for j in range(4):
            h=[next(k for k in range(x+1) if np.array_equal(np.take(f,k,axis=j),np.take(f,x,axis=j))) for x in range(4)]
            g.append(np.array(h))
        u=[tuple(int(g[j][D[x,j]]) for j in range(4)) for x in ids]
        freq=Counter(u)
        if mode=='blockasc': objective=lambda k:(freq[u[k]],u[k],int(ids[k]))
        elif mode=='blockdesc': objective=lambda k:(-freq[u[k]],u[k],int(ids[k]))
        elif mode=='blocklex': objective=lambda k:(u[k], int(ids[k]))
        elif mode=='blocklexrev': objective=lambda k:(u[k], int(ids[k]))
        else:raise ValueError(mode)
        o=np.array(sorted(range(len(ids)),key=objective,reverse=mode=='blocklexrev'),dtype=np.int64)
    elif mode.startswith('perm'):o=np.random.default_rng(int(mode[4:])).permutation(len(ids))
    else: raise ValueError(mode)
    a=original[o];ids=ids[o]
    base=columns(a.T);rest=[i for i in range(len(a)) if i not in base]
    idx=base+rest
    return a[idx],ids[idx]

def inverse(b):
    n=len(b); a=[[Q(int(x)) for x in row]+[Q(i==j) for j in range(n)] for i,row in enumerate(b)]
    for j in range(n):
        k=next(k for k in range(j,n) if a[k][j]);a[j],a[k]=a[k],a[j]
        z=a[j][j]
        a[j]=[x/z for x in a[j]]
        for i in range(n):
            if i!=j and (z:=a[i][j]):
                a[i]=[x-z*y for x,y in zip(a[i],a[j])]
    return np.array([row[n:] for row in a],dtype=object)

def tables(q,k):
    ans=[]
    for ci in range(0,k,8):
        h=[0];z=[1<<int(v) for v in q[ci:ci+8]]
        for b in range(1,1<<len(z)):
            low=b&-b;h.append(h[b^low]|z[low.bit_length()-1])
        ans.append(h)
    return ans

def permute_mask(a,tab):
    z=0
    for t,f in zip(tab,a.to_bytes(len(tab),'little')):
        if f:z|=t[f]
    return z

def generators_local(t):
    if len(t)<2:return []
    ident=bytes(range(len(t[0]))); tset={bytes(np.array(q,dtype=np.uint8)) for q in t}
    have={ident}
    gens=[]
    while have!=tset:
        q=min(tset-have); setq=q+bytes(range(len(q),256))
        gens.append(setq)
        a=list(have)
        for w in a:
            for g in gens:
                w1=w.translate(g)
                if w1 not in have:have.add(w1);a.append(w1)
    return [np.frombuffer(q[:len(t[0])],dtype=np.uint8).astype(np.int64) for q in gens]

def enum(i,mode='lex',diag=False):
    a,ids=prep(i,mode)
    n,d=a.shape
    assert d==48
    ix=list(range(48)); b=a[:48]
    winv,zscale=inverse_integral(b)
    assert int(np.max(np.abs(winv)))*d < 2**61
    coords=a@winv
    coords//=np.gcd.reduce(coords,axis=1)[:,None]
    assert np.array_equal(coords[:d],np.eye(d,dtype=np.int64))
    assert int(np.max(np.abs(coords)))*int(np.max(np.abs(b)))*d < 2**61
    s=coords@b[:,0]
    assert np.all(s>0)
    assert np.array_equal(coords@b,s[:,None]*a)
    scale=lcm(*map(int,s))
    assert scale<2**30
    assert int(np.max(np.abs(coords)))*scale < 2**61
    unsc=coords*(scale//s[:,None])
    inv=np.full(256,-1,dtype=np.int64);inv[ids]=np.arange(n)
    fs=parse()[i]
    pq=np.array(list(autos(fs)),dtype=np.int64)
    assert np.array_equal(fs.ravel()[pq],np.broadcast_to(fs.ravel(),pq.shape))
    perms=inv[pq[:,ids]]
    assert perms.min()>=0 and perms.shape[1]==n
    gmax=np.maximum.accumulate(perms,axis=1)
    active=[((1<<d)-1)^(1<<i) for i in range(d)]
    rr=np.eye(d,dtype=np.int64)
    bitrows=(n+63)//64
    for k in range(d,len(a)):
        if max(abs(int(np.min(rr))),abs(int(np.max(rr)))) * d * max(map(abs,map(int,coords[k]))) >= 2**61:
            raise OverflowError('dot guard')
        v=rr@coords[k]
        z=np.flatnonzero(v==0);pp=np.flatnonzero(v>0);nn=np.flatnonzero(v<0)
        if not len(nn): # Redundant constraint, preserve incidence
            for i in z:active[i]|=1<<k
            continue
        assert len(pp) and max(abs(int(np.min(rr))),abs(int(np.max(rr)))) * max(map(abs,map(int,v))) < 2**61
        surviving=np.flatnonzero(v>=0)
        res=list(rr[surviving]); act=[active[i]|((1<<k) if v[i]==0 else 0) for i in surviving]
        n0=len(active)
        buf=b''.join(x.to_bytes(8*bitrows,'little') for x in active)
        mask=np.frombuffer(buf,dtype='<u8').reshape(n0,bitrows)
        raw=np.unpackbits(mask.view(np.uint8),axis=1,bitorder='little')[:,:k]
        perm=np.argsort(raw.sum(axis=0),kind='stable')
        raw=raw[:,perm]
        vecs=np.packbits(raw,axis=1,bitorder='little')
        packed=[int.from_bytes(r.tobytes(),'little') for r in vecs]
        colbits=[int.from_bytes(row,'little') for row in np.packbits(raw.T,axis=1,bitorder='little')]
        # 16-row contiguous chunks. Cache intersection of up to 8 columns
        # at a time: array of 256 `int`s per chunk can be made cheaply.
        lookup=[]
        for ci in range(0,k,8):
            tab=[(1<<n0)-1]
            for x in range(1,1<<min(8,k-ci)):
                low=x&-x
                tab.append(tab[x^low] & colbits[ci+(low.bit_length()-1)])
            lookup.append(tab)
        # The current cut is fixed and the entire previously inserted point set
        # is permuted. Every crossing edge can be mapped so its negative ray
        # is the chosen representative of that ray's orbit.
        if n0>=1500:
            pgens=generators_local(perms[(perms[:,k]==k)&(gmax[:,k-1]<k)])
        else:pgens=[]
        ptabs=[tables(q,k+1) for q in pgens]
        if pgens:
            ns={active[j]:int(j) for j in nn}
            reps=[]
            while ns:
                p,j=ns.popitem()
                reps.append(j);q=[p];seen0={p}
                for k0 in q:
                    for tab in ptabs:
                        h=permute_mask(k0,tab)
                        if h in seen0:continue
                        del ns[h];seen0.add(h);q.append(h)
            nn=np.array(reps,dtype=np.int64)
        nm=mask[nn]
        cardinal=[x.bit_count() for x in packed]
        seen=set(); reject=set()
        left=[];right=[]
        nn=nn.tolist()
        newactive=[]
        for ix in pp.tolist():
            cc=nm & mask[ix]
            ccard=bitcount(cc[:,0])
            for u in range(1,bitrows):ccard+=bitcount(cc[:,u])
            matches=np.flatnonzero(ccard>=d-2).tolist()
            ai=packed[ix]; ci=cardinal[ix]; a0=active[ix]; bi=1<<ix
            for j_idx in matches:
                j=nn[j_idx]; c=ai&packed[j]
                if c in seen or c in reject:continue
                if ci!=d-1 and cardinal[j]!=d-1:
                    cb=c.to_bytes(len(lookup),'little')
                    good=bi|(1<<j)
                    common=lookup[0][cb[0]]
                    for q,vb in zip(lookup[1:],cb[1:]):
                        if common==good: break
                        if vb:common &= q[vb]
                    if common!=good:
                        if len(reject)<600000:reject.add(c)
                        continue
                left.append(ix);right.append(j)
                newactive.append((a0&active[j])|(1<<k));seen.add(c)
        if left:
            vnew=v[left,None]*rr[right] - v[right,None]*rr[left]
            gs=np.gcd.reduce(vnew,axis=1)
            newlist=list(vnew//gs[:,None])
            if pgens:
                tabs=ptabs
                transforms=[unsc[np.argsort(q)[:d]] for q in pgens]
                seen=set(newactive)
                todo=list(range(len(newlist)))
                while todo:
                    more=[]
                    for t,U in zip(tabs,transforms):
                        src=[];dst=[]
                        for a0 in todo:
                            k0=permute_mask(newactive[a0],t)
                            if k0 in seen:continue
                            seen.add(k0);src.append(a0);dst.append(k0)
                        if not src:continue
                        z=np.array([newlist[j] for j in src],dtype=np.int64)
                        if int(np.max(np.abs(z)))*int(np.max(np.abs(U)))*d>=2**61:raise OverflowError
                        z=z@U.T;gg=np.gcd.reduce(z,axis=1)
                        more.extend(range(len(newlist),len(newlist)+len(z)))
                        assert np.all(gg>0)
                        newlist.extend(z//gg[:,None]);newactive.extend(dst)
                    todo=more
            res.extend(newlist);act.extend(newactive)
        rr=np.array(res,dtype=np.int64)
        active=act
        if diag:print(k+1,len(rr),"cand",len(pp)*len(nn),"gens",len(pgens),flush=True)
        if len(rr)>250000:raise RuntimeError('cap')
    # Return full nonnegative slacks on tight vertices in original row order through exact fractions.
    # Sharing zero-incidence suffices for verifying closure.

    return rr,active,a,coords,b,winv,zscale

def inverse_integral(b):
    sol=inverse(b)
    z=lcm(*(x.denominator for x in sol.ravel()))
    soh=sol*z
    assert max(abs(x) for x in soh.ravel())*len(b) < 2**61
    w=np.array(soh,dtype=np.int64)
    assert np.array_equal(w@b,z*np.eye(len(b),dtype=np.int64))
    return w,z

def positivity_relabel(z,source):
    # Compute an explicit relabeling carrying a found positivity inequality
    # back to representative 0, and apply it to the source facet too.
    p=[(i,j,a,b) for i in range(2) for j in (2,3)
                 for a in range(4) for b in range(4)]
    arr=[(D[:,i]==a)&(D[:,j]==b) for i,j,a,b in p]
    zi=[k for k,x in enumerate(arr) if np.array_equal(z,x)]
    assert len(zi)==1
    k=next(k for k,x in enumerate(arr) if np.array_equal(parse()[0].ravel(),x))
    i,j,a,b=p[k]
    ii,jj,aa,bb=p[zi[0]]
    ax=next(q for q in AXES if q[i]==ii and q[j]==jj)
    m=[list(range(4)) for j0 in range(4)]
    m[i][a],m[i][aa]=m[i][aa],m[i][a]
    m[j][b],m[j][bb]=m[j][bb],m[j][b]
    u=np.ix_(*m)
    assert np.array_equal(z.reshape((4,)*4).transpose(ax)[u],parse()[0])
    v=source.transpose(ax)[u].ravel()
    assert rank_mod(CG[(parse()[0].ravel()==0)&(v==0)])==47
    return v

def verify_membership():
    assert all(P%q for q in range(2,isqrt(P)+1))
    assert [Q(int(t),len(CG)) for t in CG.sum(axis=0)]==ORIGIN
    assert CG.shape==(256,49) and rank_mod(CG)==49
    facets=parse()
    assert len(AXES)==8 and len(PERMS)==24
    hist=[tuple(sorted(Counter(s.ravel()).items())) for s in facets]
    sz=8*24**4
    count=[]
    for i,f in enumerate(facets):
        assert rank_mod(CG[f.ravel()==0])==48
        for j in range(i):
            if hist[i]==hist[j]:assert not equiv(f,facets[j]),(i,j)
        a=aut_fixed(f)
        assert a>0 and sz%a==0
        count.append(sz//a)
    print(f'Membership: {len(facets)} inequivalent representatives, totaling {sum(count)} distinct facets',flush=True)
    return count

def closure(i,mode='lex',diag=False,record=None):
    # The first 48 primal input rows form an integral/rational basis. r_B are
    # normal values on that basis. Invert b to express normals in CG columns.
    r,active,a,coords,b,w,z=enum(i,mode,diag)
    assert int(np.max(np.abs(w)))*int(np.max(np.abs(r)))*48<2**61
    normals=r@w.T
    normals//=np.gcd.reduce(normals,axis=1)[:,None]
    return classify(i,normals,record=record)

def rank_fraction(a):
    a=[[Q(int(x)) for x in row] for row in a]
    rank=0
    for j in range(len(a[0])):
        b=next((i for i in range(rank,len(a)) if a[i][j]),None)
        if b is None:continue
        a[rank],a[b]=a[b],a[rank]
        r=a[rank]
        for i in range(rank+1,len(a)):
            if a[i][j]:
                t=a[i][j]/r[j]
                a[i]=[x-t*y for x,y in zip(a[i],r)]
        rank+=1
    return rank

def positivity(c,m,positivity_orbits):
    # Completeness for all classes already follows from NS ascent. Count
    # positivity's neighbors via direct same-class ranks plus reciprocity.
    v=[(D[:,i]==a)&(D[:,j]==b) for i in range(2) for j in (2,3)
                    for a in range(4) for b in range(4)]
    given=parse()[0].ravel()
    assert len(v)==len({bm(r) for r in v})==c[0]==64
    assert sum(np.array_equal(given,r) for r in v)==1
    v=[r for r in v if not np.array_equal(given,r)]
    known=0
    for r in v:
        a=CG[(given==0)&(~r)]
        rank=rank_mod(a)
        if rank<47:rank=rank_fraction(a)
        assert rank<=47
        known+=rank==47
    table0={0:known}
    for i in range(1,len(c)):
        z=m[i].get(0,0)*c[i]
        assert z%c[0]==0
        # For each reverse orbit, transport one adjacency by the relabeling
        # computed above. Pair-orbit sizes, hence compression, reverse exactly.
        rev=[mult*c[i] for v,mult in positivity_orbits[i]]
        assert sum(rev)==z and all(u%c[0]==0 for u in rev)
        if z:table0[i]=z//c[0]
    print(f'Positivity: {sum(table0.values())} ridges by reciprocity; class counts {table0}',flush=True)

def choose_order(i):
    # Purely a heuristic: choose a row order that retains the largest
    # geometric symmetry in the late cuts. It changes neither inputs nor tests.
    pq=np.array(list(autos(parse()[i])),dtype=np.int64)
    scores=[]
    for name in ('blocklex','blocklexrev','blockdesc','lex'):
        a,ids=prep(i,name)
        inv=np.full(256,-1,dtype=np.int64);inv[ids]=np.arange(len(ids))
        perms=inv[pq[:,ids]]
        gmax=np.maximum.accumulate(perms,axis=1)
        score=sum(Q(1,int(((perms[:,k]==k)&(gmax[:,k-1]<k)).sum())) for k in range(len(ids)-15,len(ids)))
        scores.append((score,name))
    return min(scores)[1]

def main():
    start=monotonic()
    assert not REPRESENTATIVES
    pos=((D[:,0]==0)&(D[:,2]==0)).astype(np.int64)
    assert discover(pos)==0
    w=[]
    for k,t,lam,h in SEEDS:
        assert len(h)==49 and gcd(*h)==1
        slack=CG@np.array(h,dtype=np.int64)
        hsig=tuple(sorted(Counter(slack.ravel()).items()))
        matches=[j for j,f in enumerate(parse())
                 if tuple(sorted(Counter(f.ravel()).items()))==hsig and equiv(slack.reshape((4,)*4),f)]
        assert len(matches)<=1
        if not matches:matches=[discover(slack)]
        w.append((k,matches[0],t,lam,h))
    verify(w)
    m={};p={}
    done={0}
    while set(range(len(parse())))-done:
        # Small tight sets first discover most of the orbits cheaply.
        pending=set(range(len(parse())))-done
        i=min(pending,key=lambda j:(int((parse()[j]==0).sum()),j))
        tight=int((parse()[i]==0).sum())
        mode=choose_order(i) if tight>=150 else 'lex'
        t=monotonic()
        n,norb,m[i],p[i]=closure(i,mode,record=discover,diag='BELL_TRACE' in os.environ)
        done.add(i)
        print(f'Facet {i} (tight vertices={tight}, mode={mode}) verified in {monotonic()-t:.2f}s',flush=True)
    c=verify_membership()
    for i in m:
        for j in m:
            assert c[i]*m[i].get(j,0)==c[j]*m[j].get(i,0),(i,j)
    positivity(c,m,p)
    n=str(len(c))
    print(f'All {len(c)-1} nonpositivity classes closed in {monotonic()-start:.2f}s (plus exact positivity from NS ascent and reciprocity).')
    print(json.dumps({'interval':[n,n]}))

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('This verifier must not be run with Python optimization flags')
    main()
