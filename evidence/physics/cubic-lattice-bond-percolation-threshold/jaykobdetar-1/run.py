# SPDX-License-Identifier: Apache-2.0
"""Exact finite certificates for simple cubic bond percolation."""
import os
for _ in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_]='1'
import sys,time,json
from fractions import Fraction as F
import numpy as np

OFF=np.array([1,-1,64,-64,4096,-4096],dtype=np.int32)
D=np.arange(6,dtype=np.int32)
K=6
SHORTCUTS=tuple(range(4,K+1,2))
R=3
SLACK=1
LEAST=True
PREF=-1
BLOCK=1<<14
ADJ=np.zeros(1<<17,dtype=bool)
ADJ[OFF]=True

def decode(codes,L):
    c=codes.copy()
    step=np.empty((len(c),L),np.int8)
    for j in reversed(range(L)):
        step[:,j]=c%6
        c//=6
    ver=np.zeros((len(c),L+1),np.int32)
    np.cumsum(OFF[step],axis=1,dtype=np.int32,out=ver[:,1:])
    return step,ver

def norm1(d):
    x=(d+32)%64-32
    d=(d-x)//64
    y=(d+32)%64-32
    z=(d-y)//64
    return np.abs(x)+np.abs(y)+np.abs(z)

def expand_levels(L):
    assert 1<=L<=20 and 0<=SLACK<=5
    levels=[np.array([0],np.uint64)]
    directions=D.astype(np.uint64)
    for j in range(L):
        codes=levels[-1]
        def blocks():
            for i in range(0,len(codes),BLOCK):
                c=codes[i:i+BLOCK]
                step,ver=decode(c,j)
                new=ver[:,-1,None]+OFF
                valid=(norm1(new)<=L-(j+1)+SLACK) if j+1>R else np.ones(new.shape,bool)
                for past in range(j+1):
                    valid &= new != ver[:,past,None]
                used=(np.max(step>>1,axis=1)+1) if j else np.zeros(len(c),np.int8)
                for a in range(3):
                    valid[:,2*a] &= (used>=a)
                    valid[:,2*a+1] &= (used>a)
                yield c,valid
        if j>=12:
            n=sum(np.count_nonzero(v) for _,v in blocks())
            assert n<2**28
            out=np.empty(n,np.uint64); off=0
            for c,v in blocks():
                tmp=(6*c[:,None]+directions)[v]
                out[off:off+len(tmp)]=tmp
                off+=len(tmp)
            assert off==n
        else:
            out=np.concatenate([(6*c[:,None]+directions)[v] for c,v in blocks()])
        assert np.all(out[1:]>out[:-1])
        levels.append(out)
    return levels

def pair(s,t,step,maybe=False):
    sep=t-s
    result=(sep>=4)&(sep<=K)&(sep%2==0)
    rows=np.flatnonzero((sep==2)&(s>=0))
    first=step[rows,s[rows]]>>1
    second=step[rows,s[rows]+1]>>1
    distinct=first!=second
    done=~distinct
    good=np.zeros(len(rows),bool)
    for off in range(1,R+1):
        earlier=step[rows,np.maximum(s[rows]-off,0)]>>1
        visible=s[rows]>=off
        eligible=(earlier==first)|(earlier==second)
        add=~done&visible&eligible
        good |= add & (earlier==(first if LEAST else second))
        done |= add
    if maybe:
        good |= ~done&(s[rows]<R)
    ca=step[rows,s[rows]]
    cb=step[rows,s[rows]+1]
    count=np.zeros(len(rows),np.int8)
    pv=np.zeros(len(rows),np.int32)
    for off in range(1,R+1):
        dd=step[rows,np.maximum(s[rows]-off,0)]
        pv -= OFF[dd]
        if off%2==0:
            term=ADJ[pv-OFF[cb]].astype(np.int8)-ADJ[pv-OFF[ca]].astype(np.int8)
            count += np.where(s[rows]>=off,term,0).astype(np.int8)
    count *= PREF
    missing=np.maximum(0,R//2-s[rows]//2)
    good=(count>missing)|((count==0)&(missing==0)&good)
    if maybe:
        good|=(missing>0)&(count>=-missing)
    result[rows]=good&distinct
    return result&(s>=0)

def possible_hidden(center,ver,new,s):
    # An unobserved star must be a neighbour of the centre not visited in this
    # window (or the incoming vertex), and its graph distance from the first
    # window vertex is at least its taxicab distance. Its separation to s is
    # therefore at least s plus that distance.
    possible=np.zeros(len(s),bool)
    for o in OFF:
        w=center+o
        unseen=(w!=new)&~np.any(w[:,None]==ver,axis=1)
        d=w-ver[:,0]
        dx=(d+32)%64-32
        d=(d-dx)//64
        dy=(d+32)%64-32
        dz=(d-dy)//64
        possible |= unseen & (s+np.abs(dx)+np.abs(dy)+np.abs(dz)<=K)
    return possible

def slots(star):
    ti=np.arange(star.shape[1],dtype=np.int8)
    return np.sort(np.where(star,ti,-1),axis=1)[:,-6:]

def select(stars,t,step):
    # Most recent predecessor with a definite eligible pair, and with
    # no possible eligible successor in between. This gives outdegree ≤1.
    best=np.full(len(t),-1,np.int8)
    for j in range(stars.shape[1]-1,-1,-1):
        s=stars[:,j]
        cand=(best<0)&pair(s,t,step)
        rows=np.flatnonzero(cand)
        if not len(rows): continue
        for k in range(j+1,stars.shape[1]):
            nxt=stars[rows,k]
            block=(nxt<t[rows]) & pair(s[rows],nxt,step[rows],maybe=True)
            rows=rows[~block]
            if not len(rows): break
        best[rows]=s[rows]
    return best

def any_prior(stars,s,step,maybe):
    out=np.zeros(len(s),bool)
    for j in range(stars.shape[1]):
        out |= pair(stars[:,j],s,step,maybe=maybe)
    return out

def refund(vv,t,step):
    # Any selected pair whose start survives should receive one refund.
    # Full strict information surviving now excludes a candidate blocked
    # by an earlier successor or beaten by a more recent definite start.
    strict=select(vv,t,step)
    any_poss=np.zeros(len(t),bool)
    all_cont=np.ones(len(t),bool)
    for j in range(vv.shape[1]-1,-1,-1):
        s=vv[:,j]
        rr=np.flatnonzero((s>=strict)&pair(s,t,step,maybe=True))
        if not len(rr): continue
        for k in range(j+1,vv.shape[1]):
            nxt=vv[rr,k]
            block=(nxt<t[rr])&pair(s[rr],nxt,step[rr])
            rr=rr[~block]
            if not len(rr):break
        any_poss[rr]=True
        all_cont[rr]&=any_prior(vv[rr,:j],s[rr],step[rr],maybe=False)
    return any_poss,all_cont

def charge(v,ver,step):
    star=ADJ[v[:,None]-ver]
    c=np.count_nonzero(star,axis=1).astype(np.int8)-1
    a=np.zeros(len(v),np.int8)
    b=np.zeros(len(v),np.int8)
    tx=np.full(len(v),ver.shape[1],np.int8)
    act=np.flatnonzero(c>0)
    if len(act):
        vv=slots(star[act])
        for j in range(1,vv.shape[1]):
            rr=np.flatnonzero(vv[:,j-1]>=0)
            if not len(rr): continue
            tt=vv[rr,j]
            sub,cont=refund(vv[rr,:j],tt,step[act[rr]])
            a[act[rr]]-=sub&~cont
            b[act[rr]]-=sub&cont
    ti=np.arange(ver.shape[1],dtype=np.int8)
    for o in OFF:
        center=v+o
        target=ADJ[center[:,None]-ver]
        latest=np.max(np.where(target,ti,-1),axis=1)
        can=(latest>=0)&~np.any(center[:,None]==ver,axis=1)
        k=np.flatnonzero(can)
        if not len(k): continue
        old=slots(target[k])
        ss=select(old,tx[k],step[k])
        ok=ss>=0; k=k[ok]; s=ss[ok]; old=old[ok]
        if not len(k): continue
        cont=any_prior(old,s,step[k],maybe=True)
        unsure=(~cont)&(s<K)
        rr=np.flatnonzero(unsure)
        if len(rr):
            cont[rr]=possible_hidden(center[k[rr]],ver[k[rr]],v[k[rr]],s[rr])
        a[k]+=~cont
        b[k]+=cont
    return c,a,b

def canonical(step):
    n,L=step.shape
    used=np.zeros(n,np.int8)
    mapaxis=np.full((n,3),-1,np.int8)
    mapflip=np.zeros((n,3),np.int8)
    ii=np.arange(n)
    code=np.zeros(n,np.uint64)
    for j in range(L):
        d=step[:,j]
        a=d>>1
        vals=mapaxis[ii,a]
        fresh=vals<0
        axes=np.where(fresh,used,vals)
        mapaxis[ii,a]=axes
        used+=fresh
        flips=np.where(fresh,d&1,mapflip[ii,a])
        mapflip[ii,a]=flips
        code=code*6+((2*axes+((d&1)^flips)).astype(np.uint64))
    return code

def generate(L):
    t=time.monotonic()
    levels=expand_levels(L)
    ofs=np.cumsum([0]+[len(c) for c in levels])
    n=int(ofs[-1])
    print(f"pruned state counts L={L}, slack={SLACK}: {[len(c) for c in levels]}, total {n:,}",file=sys.stderr)
    ptr=np.empty(n+1,np.int32); ptr[0]=0
    def extensions(c,m):
        step,ver=decode(c,m)
        new=ver[:,-1,None]+OFF
        valid=np.ones(new.shape,bool)
        for past in range(m+1):
            valid &= new != ver[:,past,None]
        return step,ver,new,valid
    for m, codes in enumerate(levels):
        base=int(ofs[m])
        for i in range(0,len(codes),BLOCK):
            j=min(len(codes),i+BLOCK)
            _,_,_,valid=extensions(codes[i:j],m)
            counts=np.count_nonzero(valid,axis=1)
            ii,jj=base+i,base+j
            assert int(ptr[ii])+int(counts.sum())<2**31
            np.cumsum(counts,out=ptr[ii+1:jj+1])
            ptr[ii+1:jj+1]+=ptr[ii]
    edges=np.empty(int(ptr[-1]),dtype=np.uint32)
    nbit=(n-1).bit_length()
    maplab=np.full(6*121,-1,dtype=np.int16)
    rlab=[]
    for m,codes in enumerate(levels):
        base=int(ofs[m])
        for i in range(0,len(codes),BLOCK):
            j=min(len(codes),i+BLOCK)
            ii,jj=base+i,base+j
            if ptr[ii]==ptr[jj]: continue
            step,ver,new,valid=extensions(codes[i:j],m)
            u,d=np.nonzero(valid)
            nv=new[u,d]
            path=np.concatenate((step[u],d[:,None].astype(np.int8)),axis=1)
            c,a,b=charge(nv,ver[u],path)
            assert np.min(c)>=0 and np.max(c)<=5
            assert np.min(a)>=-5 and np.max(a)<=5 and np.min(b)>=-5 and np.max(b)<=5
            w=(c.astype(np.uint16)*121 + (a.astype(np.int16)+5)*11 + (b.astype(np.int16)+5)).astype(np.uint16)
            newlabels=np.unique(w)
            newlabels=newlabels[maplab[newlabels]<0]
            for label in newlabels:
                assert len(rlab)<(1<<(32-nbit))
                maplab[label]=len(rlab)
                rlab.append(int(label))
            dest=np.empty(len(nv),np.uint32)
            waiting=np.ones(len(nv),bool)
            for length in range(min(L,m+1),-1,-1):
                drop=m+1-length
                ok=waiting if length<=R else waiting&(norm1(nv-ver[u,drop])<=L-length+SLACK)
                rr=np.flatnonzero(ok)
                if not len(rr): continue
                key=canonical(path[rr,drop:])
                targ=levels[length]
                k=np.searchsorted(targ,key)
                assert np.max(k)<len(targ) and np.all(targ[k]==key)
                dest[rr]=int(ofs[length])+k.astype(np.uint32)
                waiting[rr]=False
                if not np.any(waiting):break
            assert not np.any(waiting)
            edges[ptr[ii]:ptr[jj]]=dest | (maplab[w].astype(np.uint32)<<nbit)
    print(f"graph: L={L}, {n:,} states, {len(edges):,} transitions, {len(rlab)} labels, {time.monotonic()-t:.2f}s",file=sys.stderr)
    return ptr,edges,nbit,np.array(rlab,np.int32)

def evaluate(ptr,edges,nbit,labels,p,iters=90):
    # Non-rigorous iterate; exact rounded-up weights used in certify().
    n=len(ptr)-1
    f1=1-p*p
    f2=1-p*p/(1+p)
    coeff=np.array([p*(1-p)**c*f1**a*f2**b for c in range(6) for a in range(-5,6) for b in range(-5,6)],dtype=np.float64)[labels]
    x=np.ones(n,dtype=np.float64)
    mask=(1<<nbit)-1
    def sweep(update):
        rho=0.
        for i in range(0,n,BLOCK*8):
            j=min(i+BLOCK*8,n)
            a,b=int(ptr[i]),int(ptr[j])
            ix=np.flatnonzero(ptr[i:j]!=ptr[i+1:j+1])+i
            if len(ix):
                w=edges[a:b]
                yy=np.add.reduceat(coeff[w>>nbit]*x[w&mask],ptr[ix]-a)
                if update:
                    x[i:j]=1e-9
                    x[ix]=np.maximum(yy*np.float64(1.00006),1e-9)
                else:
                    rho=max(rho,float(np.max(yy/x[ix])))
            elif update:
                x[i:j]=1e-9
        if update: x[:]/=np.max(x)
        return rho
    for _ in range(iters):
        sweep(True)
    rho=sweep(False)
    print(f"p={p:.8f} rho~{rho:.10f}", file=sys.stderr)
    return x

def certify(ptr,edges,nbit,labels,p,x):
    f1=1-p*p
    f2=1-p*p/(1+p)
    unit=1<<34
    q=1-p
    assert q<=f1**4
    def ceiling(z):
        return -((-z.numerator)//z.denominator)
    co=np.array([ceiling(unit*p*q**c*f1**a*f2**b) for c in range(6) for a in range(-5,6) for b in range(-5,6)],np.uint64)[labels]
    X=x.view(np.uint64)
    for i in range(0,len(X),BLOCK):
        j=min(i+BLOCK,len(X))
        X[i:j]=np.maximum(1,np.rint((1<<27)*x[i:j])).astype(np.uint64)
    cap=min((2**64-1)//(int(np.max(co))*6),(2**64-1)//unit)
    assert int(np.max(X))<=cap
    mask=(1<<nbit)-1
    # Integer relaxation only seeks a witness, then strict row verification
    # below accepts it. The finite cap controls overflow even if it diverges.
    for passnum in range(16):
        bad=0
        worst=0.
        for i in range(0,len(X),BLOCK):
            j=min(i+BLOCK,len(X))
            a,b=int(ptr[i]),int(ptr[j])
            ix=np.flatnonzero(ptr[i:j]!=ptr[i+1:j+1])+i
            if len(ix):
                w=edges[a:b]
                got=np.add.reduceat(co[w>>nbit]*X[w&mask],ptr[ix]-a)
                goal=unit*X[ix]
                badix=got>=goal
                if np.any(badix):
                    new=got[badix]//unit+1
                    assert int(np.max(new))<=cap
                    X[ix[badix]]=new
                    bad+=int(np.count_nonzero(badix))
                worst=max(worst,float(np.max(got/goal)))
        if not bad:
            break
        print(f'exact relaxation pass {passnum+1}: increased {bad} entries',file=sys.stderr)
    else:
        raise AssertionError("no strict integer supervector found")
    print(f'exact row-ratio maximum (display only): {worst:.12f}',file=sys.stderr)


from collections import deque
from math import comb
import sys,time

def cells():
    parts={}
    ix=[]
    def idx(key):
        if key not in parts: parts[key]=len(parts)
        return parts[key]
    for m in range(8):
        groups=[1,2,4]
        for e,(a,b) in enumerate(((0,1),(1,2),(2,0))):
            if m>>e&1:
                merged=groups[a]|groups[b]
                groups=[merged if mask&merged else mask for mask in groups]
        masks=[sum(15<<(4*i) for i in range(3) if g>>i&1) for g in sorted(set(groups))]
        for s in range(4096):
            key=tuple(sorted(a for g in masks if (a:=g&s).bit_count()>=2))
            ix.append(idx(key))
    rank=lambda key:sum(a.bit_count()-1 for a in key)
    ordered=sorted(parts,key=lambda key:(rank(key),key))
    new=[0]*len(parts)
    for i,k in enumerate(ordered):
        new[parts[k]]=i
    ix=[new[i] for i in ix]

    # For each nontrivial port block, build the bitset of partitions
    # that keep all of its members in a single (possibly larger) block.
    contain=[0]*4096
    for i,key in enumerate(ordered):
        bit=1<<i
        for block in key:
            ss=block
            while ss:
                if ss&(ss-1):
                    contain[ss]|=bit
                ss=(ss-1)&block
    allbits=(1<<len(parts))-1
    supers=[]
    for key in ordered:
        v=allbits
        for mask in key:
            v&=contain[mask]
        supers.append(v)
    # In ascending order of rank, choose each minimal strict coarsening
    # and remove its entire upper cone. This is the exact cover graph
    # on the supported partition poset.
    edges=[]
    for i,up in enumerate(supers):
        todo=up&~(1<<i)
        while todo:
            bit=todo&-todo
            j=bit.bit_length()-1
            assert j>i
            edges.append((i,j))
            todo&=~supers[j]
    print(f"cell {len(parts)} partitions, {len(edges)} order arcs",file=sys.stderr)
    return len(parts),ix,edges

def flow(n,ar,source,sink,want):
    adj=[[] for _ in range(n)]
    caps=[]
    beto=[]
    def add(a,b,c):
        e=len(caps); adj[a].append(e); adj[b].append(e+1)
        beto.extend((b,a)); caps.extend((c,0))
    for a,b,c in ar:
        add(a,b,c)
    value=0
    sys.setrecursionlimit(max(1000,2*n+10))
    while value<want:
        lev=[-1]*n; lev[source]=0
        q=deque([source])
        while q:
            a=q.popleft()
            la=lev[a]+1
            for e in adj[a]:
                b=beto[e]
                if caps[e]>0 and lev[b]<0:
                    lev[b]=la; q.append(b)
        if lev[sink]<0: break
        pos=[0]*n
        def send(a,z):
            if a==sink:return z
            la=lev[a]+1
            aa=adj[a]
            i=pos[a]
            while i<len(aa):
                e=aa[i]; b=beto[e]
                if lev[b]==la and caps[e]>0:
                    zz=send(b,min(z,caps[e]))
                    if zz:
                        caps[e]-=zz; caps[e^1]+=zz
                        pos[a]=i
                        return zz
                i+=1
            pos[a]=i
            return 0
        while value<want:
            zz=send(source,want-value)
            if not zz:break
            value+=zz
    # Check the returned transport directly, independent of the search logic.
    balance=[0]*n
    for i,(a,b,c) in enumerate(ar):
        sent=caps[2*i+1]
        assert 0<=sent<=c
        balance[a]-=sent
        balance[b]+=sent
    assert balance[source]==-value and balance[sink]==value
    assert all(z==0 for i,z in enumerate(balance) if i not in (source,sink))
    return value

def test(graph,u,v):
    n,ix,edges=graph
    D=10**15
    U=int(u*D); V=int(v*D)
    assert u==F(U,D) and v==F(V,D) and 0<U<V<D
    unit=6*D**50
    def tab(x):
        return [6*(x*x)**k*(D*D-x*x)**(3-k)*x**j*(D-x)**(12-j)*D**32
                for k in range(4) for j in range(13)]
    p,q=tab(U),tab(V)
    mu=[0]*n; nu=[0]*n
    for a in range(8):
        k=a.bit_count()*13
        aa=a<<12
        for b in range(4096):
            j=b.bit_count()+k
            i=ix[aa|b]
            mu[i]+=q[j]; nu[i]+=p[j]
    # Partial alternate sheets: each physically reached copy can supply
    # fresh rerolls for its own vertex, without all three copies linking.
    tri=((0,1),(1,2),(2,0))
    den=D*D
    x=U*U
    aug=[0]*27
    # Choose the marked tree and orientation uniformly before exploration.
    # For all-open cells, always examine the marked tree first (it reaches
    # every vertex from any entry); refine port rerolls by both shifted trees.
    for e,(v,w) in enumerate(tri):
        tree=[edge for j,edge in enumerate(tri) if e!=j]
        for a,b in ((v,w),(w,v)):
            def comp(root,em):
                v=1<<root
                for _ in (0,1):
                    for k,(c,d) in enumerate(tree):
                        if em>>k&1 and v&((1<<c)|(1<<d)):
                            v|=(1<<c)|(1<<d)
                return v
            for z in range(32):
                pp=comp(b,z&3)
                mm=comp(a,z>>2&3) if z>>4 else 0
                m=sum(((pp>>i&1)+(mm>>i&1))*3**i for i in range(3))
                k=3+z.bit_count()
                aug[m]+=x**k*(den-x)**(8-k)
                # Marked tree open, marked chord closed: only the reverse route.
                m=sum((mm>>i&1)*3**i for i in range(3))
                aug[m]+=x**(k-1)*(den-x)**(9-k)
    assert sum(aug)==6*(x**3+x*x*(den-x))*den**5
    # Exactly two open with a different marked tree: full-sheet fallback.
    aug[1+3+9]+=12*x**5*(den-x)*den**2
    prob=[[[0]*(n+1) for n in (3,4)] for _ in range(3)]
    for r in range(3):
        fail=(D-U)**(r+1)
        win=D**(r+1)-fail
        for j,width in enumerate((3,4)):
            for k in range(width+1):
                prob[r][j][k]=win**k*fail**(width-k)*D**((2-r)*width)
    for b in range(1,4096,2):
        i=ix[(7<<12)|b]
        k0=(b&14).bit_count()
        k1=(b&240).bit_count()
        k2=(b>>8).bit_count()
        before=prob[0][0][k0]*prob[0][1][k1]*prob[0][1][k2]
        for m in range(1,27):
            if aug[m]:
                after=prob[m%3][0][k0]*prob[m//3%3][1][k1]*prob[m//9][1][k2]
                nu[i]+=U*aug[m]*(after-before)
    assert sum(mu)==sum(nu)==unit and min(nu)>=0
    sur=[(i,a-b) for i,(a,b) in enumerate(zip(mu,nu)) if a>b]
    defic=[(i,b-a) for i,(a,b) in enumerate(zip(mu,nu)) if b>a]
    want=sum(z for _,z in sur)
    assert want==sum(z for _,z in defic)
    ar=[(n,i,z) for i,z in sur]+[(i,n+1,z) for i,z in defic]
    ar.extend((a,b,want) for a,b in edges)
    got=flow(n+2,ar,n,n+1,want)
    print(f"u={float(u):.15f}, upper={float(u*u):.15f}, flow={float(got/want) if want else 1.}, slack={(want-got)/unit:.6g}",file=sys.stderr)
    return got==want


HALF=F('.58931735')
COMP=F('0.589318551662733')

def upper_bound():
    def proj(v):
        x,y,z=v
        return x-z,y-z
    lift=[(1,0,0),(0,1,0),(0,0,1)]
    dirs=[proj(v) for v in lift]
    dirs += [(-x,-y) for x,y in dirs]
    assert len(set(dirs))==6
    z=[(0,0)]
    for a,b in dirs[:3]:
        x,y=z[-1]
        z.append((x+a,y+b))
    assert z[0]==z[-1] and tuple(map(sum,zip(*lift)))==(1,1,1)
    tri=set(z[:-1])
    assert len(tri)==3 and {sum(t)%3 for t in tri}=={0,1,2}
    assert sum((x+dx,y+dy) in tri for x,y in tri for dx,dy in dirs)==6
    assert sum((x+dx,y+dy) not in tri for x,y in tri for dx,dy in dirs)==12
    u,v=HALF,COMP
    def critical_poly(p):
        return p**3-3*p+1
    assert 0<u*u<v*v<F(1,2)
    assert critical_poly(u*u)>0>critical_poly(v*v)
    assert test(cells(),u,v)
    return u*u


if __name__=="__main__":
    p=F(22531,100000)
    graph=generate(15)
    x=evaluate(*graph,float(p),iters=100)
    certify(*graph,p,x)
    del graph,x
    print(json.dumps({"interval":[str(p),str(upper_bound())]}))
