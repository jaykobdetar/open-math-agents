#!/usr/bin/env python3
"""Verify a finite-degree-aware hard-core contraction over every stated interval."""
from bisect import bisect_left, bisect_right
from fractions import Fraction as F
from functools import lru_cache
import time
import json
import numpy as np

XY=((1,0),(0,1),(-1,0),(0,-1))
DT=(0,1,3)
DREV={v:i for i,v in enumerate(XY)}

def branching(L, policy):
    """Certain short occupied closures are rejected; uncertainty can only add vertices."""
    @lru_cache(maxsize=32768)
    def points(word):
        x=y=d=0
        out=[(x,y,d)]
        for t in word:
            d=(d+DT[t])&3
            dx,dy=XY[d]
            x+=dx;y+=dy
            out.append((x,y,d))
        return out
    def step(word,last):
        prev,w=word
        seq=w+(last,)
        seen=points(seq)
        x,y,_=seen[-1];m=len(seq)
        for i,(xi,yi,di) in enumerate(seen[:-1]):
            dx,dy=x-xi,y-yi
            if dx==dy==0:
                return None
            if i==m-1 or abs(dx)+abs(dy)!=1 or m-i+1>L: continue
            turn=(DREV[dx,dy]-di)&3
            if turn==2: continue
            r=policy[prev if i==0 else seq[i-1]]
            if r[seq[i]]<r[DT.index(turn)]:
                return None
        for i,(xi,yi,_) in enumerate(seen[:-1]):
            if m-i+abs(x-xi)+abs(y-yi)<=L:
                return ((prev if i==0 else seq[i-1]),seq[i:])
        return (seq[-1],())
    allsame=policy[0]==policy[1]==policy[2]
    def state(s):
        if s is None:return None
        if allsame:return (0,s[1])
        return s
    # If the remembered previous turn differs, safely include all three.
    states=[(k,()) for k in range(1 if allsame else 3)]
    idx={w:k for k,w in enumerate(states)}
    rows=[]
    for w in states:
        row=[]
        for k in range(3):
            q=state(step(w,k))
            if q is not None:
                j=idx.setdefault(q,len(states))
                if j==len(states):states.append(q)
                row.append(j)
        rows.append(tuple(row))
    points.cache_clear()
    part=list(map(len,rows))
    n=len(set(part))
    while True:
        d={};cls=[]
        for i,row in enumerate(rows):
            sig=(part[i],tuple(sorted(part[j] for j in row)))
            cls.append(d.setdefault(sig,len(d)))
        part=cls
        if len(d)==n:break
        n=len(d)
    reduced=[None]*n
    for i,row in enumerate(rows):
        new=tuple(sorted(part[j] for j in row))
        k=part[i]
        if reduced[k] is not None and new!=reduced[k]:raise RuntimeError("inexact bisimulation")
        reduced[k]=new
    print("rows",len(rows),n,flush=True)
    return reduced

def tables(lo,hi,G,scale=10**9):
    den=2**48
    num=int((float(1+hi)**(-1/G))*den)
    r=F(num,den)
    while r**G*(1+hi)>1:
        num-=1;r=F(num,den)
    # Rational powers are exact; choice of r is heuristic but covered by the check above.
    xp=[F(1)]
    for b in range(3*G):
        xp.append(xp[-1]*r)
    xr=list(reversed(xp[:G+1]))
    first=[]
    for d in range(4):
        max_alpha=F(1)/(1+lo/(1+hi)**d)
        first.append(max(0,G-bisect_right(xr,max_alpha)))
    # first[d] is the first bin b with r**(b+1) <= max_alpha.
    for d,b in enumerate(first):
        a=F(1)/(1+lo/(1+hi)**d)
        if not (0<=b<G and xp[b+1]<=a and (b==0 or xp[b]>a)):
            raise RuntimeError(f"bad first allowed bin {d=} {b=}")
    out={}
    for m in range(1,4):
        ts=[[] for _ in range(G)]
        for B in range(m*(G-1)+1):
            a0=1/(1+hi*xp[B]);a1=1/(1+lo*xp[B+m])
            blo=max(0,G-bisect_right(xr,a1))
            bhi=min(G-1,G-bisect_left(xr,a0))
            for b in range(blo,bhi+1):
                if xp[b]<a0 or xp[b+1]>a1:
                    continue
                v=(1-max(a0,xp[b+1]))*scale
                f=(v.numerator+v.denominator-1)//v.denominator
                ts[b].append((B,f))
        out[m]=ts
    return r,first,out




"""Batched exact max-plus certificate with numerical candidate generation."""
from collections import defaultdict
import time
import numpy as np

ROUND=10**9
EPS=1e-4

def convolution(a,b):
    if a.shape[1]>b.shape[1]:a,b=b,a
    n,ka=a.shape; kb=b.shape[1]
    if n!=b.shape[0] or a.dtype!=b.dtype:raise RuntimeError("convolution dimensions types disagree")
    # Every output index is reached by some pair of indices and a,b are positive.
    out=np.zeros((n,ka+kb-1),dtype=a.dtype)
    for i in range(ka):
        sl=out[:,i:i+kb]
        np.maximum(sl,a[:,i,None]+b,out=sl)
    return out

class GridOperator:
    def __init__(self,rows,G,first,tables):
        self.n=len(rows); self.G=G; self.first=first
        groups=defaultdict(list)
        for i,r in enumerate(rows):
            if not r: continue
            sr=sorted(r,key=lambda j:(len(rows[j]),j))
            groups[tuple(first[len(rows[j])] for j in sr)].append((i,*sr))
        self.groups=[(k,np.asarray(v,dtype=np.intp)) for k,v in groups.items()]
        self.tables={}
        for m,t in tables.items():
            width=max(map(len,t))
            ind=np.zeros((G,width),dtype=np.intp)
            coef=np.zeros((G,width),dtype=np.int64)
            for b,row in enumerate(t):
                for j,(B,f) in enumerate(row):
                    if not (0<=B<=m*(G-1) and 0<=f<=ROUND):
                        raise RuntimeError("invalid exact interval multiplier")
                    ind[b,j]=B;coef[b,j]=f
            self.tables[m]=(ind,coef,(coef/ROUND).astype(np.float32))

    def blocks(self,p):
        if p.shape!=(self.n,self.G) or p.dtype not in (np.dtype('uint32'),np.dtype('float32')):
            raise RuntimeError("bad weight type or shape")
        exact=p.dtype==np.uint32
        dtype=np.int64 if exact else np.float32
        for offsets,sizes in self.groups:
            d=len(offsets)
            for start in range(0,len(sizes),64):
                ids=sizes[start:start+64].T
                ai=[p[ids[j+1],offsets[j]:].astype(dtype,copy=False) for j in range(d)]
                vals={1:list(zip(offsets,ai))}
                for a in range(d):
                    for b in range(a+1,d):
                        C=convolution(ai[a],ai[b]); shift=offsets[a]+offsets[b]
                        vals.setdefault(2,[]).append((shift,C))
                        if d==3 and a==0 and b==1:
                            E=convolution(ai[2],C)
                            vals[3]=[(shift+offsets[2],E)]
                f=self.first[d]
                tgt=np.zeros((ids.shape[1],self.G-f),dtype=dtype)
                for m,arr in vals.items():
                    whole=np.zeros((ids.shape[1],m*(self.G-1)+1),dtype=dtype)
                    for shift,C in arr:
                        sl=whole[:,shift:shift+C.shape[1]]
                        np.maximum(sl,C,out=sl)
                    ind,num,approx=self.tables[m]
                    coef=num if exact else approx
                    z=np.max(whole[:,ind[f:]]*coef[f:],axis=-1)
                    np.maximum(tgt,z,out=tgt)
                yield ids[0], f, tgt

    def apply(self,p):
        out=np.zeros_like(p)
        for parents,f,q in self.blocks(p):
            out[parents,f:]=q
        return out

    def make(self,initial=None,steps=70,go=0.99995,verbose=True):
        p=np.ones((self.n,self.G),dtype=np.float32) if initial is None else initial.copy()
        if not np.isfinite(p).all() or p.min()<=0:raise RuntimeError("unusable numerical seed")
        p=np.maximum(p/np.max(p),EPS)
        start=time.monotonic()
        for it in range(steps+1):
            q=self.apply(p)
            g=float(np.max(q/p))
            if verbose and (it%5==0 or it==steps or g<go):
                print("numeric weight candidate",it,"approx ratio",g,"s",round(time.monotonic()-start,2),flush=True)
            if g<go or (it==steps and g<1):return p
            q/=np.max(q)
            np.maximum(q,EPS,out=q)
            p=q
        raise RuntimeError(f"could not generate numeric contraction witness: final approximate ratio={g}")

    def check(self,p):
        if not (np.isfinite(p).all() and p.min()>0 and p.max()<=1):
            raise RuntimeError("bad numerical proposal before quantizing")
        w=np.empty(p.shape,dtype=np.uint32)
        for k in range(0,self.n,1024):
            sl=slice(k,k+1024)
            w[sl]=np.maximum(1,np.rint(float(3*10**9)*p[sl].astype(np.float64))).astype(np.uint32)
        if not (int(w.min())>0 and int(w.max())<=3*10**9):
            raise RuntimeError("bad witness weights")
        if 3*int(w.max())*ROUND>=2**63:raise RuntimeError("int64 overflow risk")
        gamma=0.0
        for parents,first,lhs in self.blocks(w):
            rhs=ROUND*w[parents,first:].astype(np.int64)
            if np.any(lhs>=rhs):
                k,b=np.unravel_index(int(np.argmax(lhs-rhs)),lhs.shape)
                raise RuntimeError(f"exact contraction failed at row {parents[k]}, bin {first+b}: {lhs[k,b]}/{rhs[k,b]}")
            # Each comparison was exact. The output ratio is diagnostic only.
            gamma=max(gamma,float(np.max(lhs/rhs)))
        return gamma
# The starting lower endpoint and the final upper endpoint are published
# bounds, from Sinclair et al. and Blanca et al., cited in the README.
START=F("2.538")
END=F("2.76")
UPPER=F("5.3506")
SCHEDULE=(
    ("2.538","2.60",10,96,45),
    ("2.60", "2.66",12,192,55),
    ("2.66", "2.71",14,256,60),
    ("2.71", "2.72",14,256,60),
    ("2.72", "2.74",16,256,65),
    ("2.74", "2.75", 16, 384, 55),
    ("2.75", "2.76", 16, 512, 52),
)

def verify_schedule():
    lo=START
    graphs={}
    last_shape=None
    last=None
    for a,b,L,G,m in SCHEDULE:
        a,b=F(a),F(b)
        if a!=lo or not a<b:
            raise RuntimeError("activity interval has a gap or nonpositive width")
        if L not in graphs:
            graphs[L]=branching(L,((2,0,1),)*3)
        rows=graphs[L]
        _,first,coef=tables(a,b,G)
        op=GridOperator(rows,G,first,coef)
        seed=None
        if last_shape is not None and last_shape[0]==L:
            oldG=last_shape[1]
            if oldG==G:
                seed=last
            else:
                x=(np.arange(G,dtype=np.float32)+.5)*(oldG/G)-.5
                x=np.clip(x,0,oldG-1)
                j=x.astype(np.intp);f=(x-j).astype(np.float32)
                seed=np.empty((len(rows),G),dtype=np.float32)
                for k in range(0,len(rows),256):
                    sl=slice(k,k+256)
                    seed[sl]=(1-f)*last[sl,j]+f*last[sl,np.minimum(oldG-1,j+1)]
        p=op.make(initial=seed,steps=m,go=(.999996 if b==END else .99992),verbose=False)
        # Numerical candidate generation and approximate diagnostics are
        # non-authoritative. The contraction check compares every integer row.
        try:
            gamma=op.check(p)
        except RuntimeError:
            # More iterations provide more headroom on platforms with
            # different roundoff. The same exact check is required.
            p=op.make(initial=p,steps=12,go=0.0,verbose=False)
            gamma=op.check(p)
        lo=b
        last_shape=(L,G)
        last=p
        print("Exact inequalities passed on", str(a),str(b),"L",L,"G",G,"approx max ratio",gamma,flush=True)
    if lo!=END or END>UPPER:
        raise RuntimeError("incomplete coverage or malformed enclosure")
    print(json.dumps({"interval":[str(END),str(UPPER)]}))

if __name__=="__main__":
    verify_schedule()
