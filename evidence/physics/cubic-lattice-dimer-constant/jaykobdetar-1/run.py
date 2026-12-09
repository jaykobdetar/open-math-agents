"""Bipartite two-site vacancy refinements; only exact integer arithmetic."""
from functools import lru_cache
import numpy as np

@lru_cache(maxsize=96)
def pair_caps(du,dv,adj,MASS,TGRID):
    if not (0<=du<=6 and 0<=dv<=6 and adj in (0,1)):
        raise ArithmeticError("invalid two-site competitor degree")
    # f=adj+1/t+(du+dv)/(1+5t)+du*dv*t/(1+5t)^2
    # is decreasing; endpoint ceil of the reciprocal scaled by MASS.
    out=[0]
    for n in range(1,TGRID):
        d=TGRID-n
        z=d+5*n
        top=MASS*n*z*z
        bot=adj*n*z*z+d*z*z+(du+dv)*d*n*z+du*dv*n*n*d
        out.append((top+bot-1)//bot)
    return np.array(out,dtype=np.int64)

def characterize(u,v,holes,nbr):
    A=[a for a in nbr(u) if a not in holes]
    C=[a for a in nbr(v) if a not in holes]
    adjacent=int(v in A)
    d0,d1=len(A)-adjacent,len(C)-adjacent
    return min(d0,d1),max(d0,d1),adjacent

def enhance_pair_lower(p,n,d,ul,ur,vl,vr,adj,MASS):
    # By the odd-path matching identity, the joint vacancy is at least
    # the product. For adjacent sites it is at least the product plus
    # t times the square of the joint vacancy.
    den=d*MASS
    a=np.maximum(n*ul*vr//den,n*vl*ur//den)
    np.maximum(p,a,out=p)
    if adj:
        if not (p<=MASS).all():
            raise ArithmeticError("adjacent joint bound above unit occupancy")
        for _ in range(4):
            np.maximum(p,a+p*p//MASS,out=p)
    return p


"""Triples of odd edges in the positive two-site occupancy identity."""
import numpy as np

def interior_edge_roots(u,v,holes,bank,nbr,depth):
    H=holes|{u,v}
    seeds=[a for a in nbr(u) if a not in H]
    dest=set(b for b in nbr(v) if b not in H)
    paths=[]
    for a in seeds:
        for b in nbr(a):
            if b not in dest:continue
            paths.append((bank.add(a,H,depth),bank.add(b,H|{a},depth),
                          bank.add(b,H,depth),bank.add(a,H|{b},depth)))
    return paths

def enhance_length_three(p,n,d,ul,ur,vl,vr,adj,paths,lo,MASS):
    p=enhance_pair_lower(p,n,d,ul,ur,vl,vr,adj,MASS)
    if not paths:return p
    den=d*MASS
    a=np.maximum(n*ul*vr//den,n*vl*ur//den)
    coef=np.full(len(n),MASS*int(adj),dtype=np.int64)
    for u,x,v,y in paths:
        h=np.maximum(n*lo[u,:-1]*lo[x,1:]//den,n*lo[v,:-1]*lo[y,1:]//den)
        h=np.minimum(h,MASS)
        coef+=h*h//MASS
    for _ in range(3):
        s=np.minimum(p,2*MASS)
        z=a+(s*s//MASS)*coef//MASS
        np.maximum(p,z,out=p)
    return p


"""Bound local vacancy probabilities on a truncated path tree using exact integers."""
from itertools import product
from bisect import bisect_right
import numpy as np

MASS = 1 << 24
TGRID = 4096
DEPTH = 6
DIRECTIONS=((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))

def nbr(v):
    for a,b,c in DIRECTIONS:
        yield v[0]+a,v[1]+b,v[2]+c

class ShapeBank:
    def __init__(self):
        self.key={}
        self.shapes=[]
    def add(self,point,holes,depth):
        available=[v for v in nbr(point) if v not in holes]
        if not available or depth==0:
            signature=(0,len(available))
        else:
            holes.add(point)
            signature=(1,*sorted(self.add(v,holes,depth-1) for v in available))
            holes.remove(point)
        idx=self.key.get(signature)
        if idx is None:
            idx=self.key[signature]=len(self.shapes)
            self.shapes.append(signature)
        return idx
    def eval(self,start,stop):
        n=np.arange(start,stop,dtype=np.int64)
        d=TGRID-n
        dm=d*MASS; dm2=dm*MASS
        lo=np.empty((len(self.shapes),len(n)),dtype=np.int64)
        hi=np.empty_like(lo)
        for k,sig in enumerate(self.shapes):
            if sig[0]==0:
                lo[k]=dm2//(dm+sig[1]*n*MASS)
                hi[k].fill(MASS)
            else:
                ids=sig[1:]
                a=dm+n*hi[list(ids)].sum(axis=0)
                b=dm+n*lo[list(ids)].sum(axis=0)
                lo[k]=dm2//a
                hi[k]=(dm2+b-1)//b
        return lo,hi

class RMQ:
    def __init__(self,a):
        self.minima=[list(map(int,a))]
        k=1
        while 2*k<=len(a):
            prev=self.minima[-1]
            self.minima.append([min(prev[i],prev[i+k]) for i in range(len(a)-2*k+1)])
            k*=2
    def query(self,l,r):
        if not 0<=l<=r<TGRID:raise ArithmeticError("bad range for a local activity table")
        k=(r+1-l).bit_length()-1
        return min(self.minima[k][l],self.minima[k][r+1-(1<<k)])

def block_roots(bank,depth):
    for j,(B,x,y) in enumerate([(set(product(range(-3,1),(0,1),(0,))),(0,0,0),(0,1,0)),
                  (set(product((0,1),repeat=3)),(1,1,0),(1,1,1)),
                  ({(0,0,1),(1,0,1),(0,0,0),(0,1,0),(1,0,0),(1,1,0)},(1,0,0),(1,1,0)),
                  ({(0,0,1),(0,1,1),(0,0,0),(0,1,0),(1,0,0),(1,1,0)},(1,0,0),(1,1,0))]):
        xx=[u for u in nbr(x) if u not in B]
        yy=[v for v in nbr(y) if v not in B]
        d=depth if j<2 else min(depth,8 if j==2 else 6)
        r={u:bank.add(u,B,d) for u in xx+yy}
        pairs=[]
        for u in xx:
            for v in yy:
                if u==v:raise ArithmeticError("neighbors of adjacent sites need opposite parity")
                a=bank.add(v,B|{u},d)
                b=bank.add(u,B|{v},d)
                paths=interior_edge_roots(u,v,B,bank,nbr,min(d,5))
                pairs.append((r[u],a,r[v],b,v in set(nbr(u)),paths))
        yield list(r.values()),pairs

class DensityBounds:
    def __init__(self,lo,hi):
        self.L=list(map(int,np.maximum.accumulate(lo[::-1])))
        self.U=list(map(int,np.minimum.accumulate(hi)[::-1]))
    def indices(self,q_lo,q_hi,SCALE):
        a=(SCALE-6*q_lo)*MASS//SCALE
        b=((SCALE-6*q_hi)*MASS+SCALE-1)//SCALE-1
        left=max(0,TGRID-1-bisect_right(self.L,a))
        right=TGRID-bisect_right(self.U,b)
        return left,right

def block_extension_tables(depth=DEPTH, verbose=False):
    # At most TGRID*MASS^2, plus the largest if rounding upward;
    # all denominator products use at most six children of scaled mass ≤ MASS.
    if TGRID*MASS*MASS + 7*TGRID*MASS >= 2**63:
        raise ArithmeticError("activity table exceeds safe int64 arithmetic")
    bank=FastShapeBank(depth)
    roots=list(block_roots(bank,depth))
    vacancy=bank.add((0,0,0),set(),depth)
    ml=np.empty(TGRID,dtype=np.int64)
    mh=np.empty_like(ml)
    if verbose:print("local tree shapes",len(bank.shapes),"depth",depth,flush=True)
    size=bank.freeze()
    batch=max(3,min(128,8_000_000//size))
    tables=[np.full(TGRID,MASS,dtype=np.int64) for _ in roots]
    for start in range(0,TGRID-1,batch):
        stop=min(start+batch,TGRID-1)
        lo,hi=bank.eval(start,stop+1)
        ml[start:stop+1]=lo[vacancy]
        mh[start:stop+1]=hi[vacancy]
        n=np.arange(start,stop,dtype=np.int64)
        d=TGRID-n
        for tab,(single,pairs) in zip(tables,roots):
            answer=MASS+(d-1)*MASS//(n+1)+np.sum(lo[single,1:],axis=0)
            for u,a,v,b,adj,paths in pairs:
                p=n*lo[u,:-1]*lo[a,1:]//(d*MASS)
                q=n*lo[v,:-1]*lo[b,1:]//(d*MASS)
                np.maximum(p,q,out=p)
                answer+=enhance_length_three(p,n,d,lo[u,:-1],lo[u,1:],lo[v,:-1],lo[v,1:],adj,paths,lo,MASS)
            tab[start:stop]=answer
    return [RMQ(t) for t in tables[:2]]+[DensityBounds(ml,mh),RMQ(tables[2]),RMQ(tables[3])]



"""Memoized translated/rotated local path trees; numeric evaluator from local_density."""
from functools import lru_cache
from itertools import product
from bisect import bisect_left
from collections import defaultdict
import numpy as np

# Local offsets remain within 21 in any coordinate (60-wide codes).
BASE=60
CENTER=30*(BASE*BASE+BASE+1)
DELTAS=(BASE*BASE,-BASE*BASE,BASE,-BASE,1,-1)

def enc(a,b,c): return CENTER+a*BASE*BASE+b*BASE+c

class FastShapeBank(ShapeBank):
    def __init__(self,depth=14):
        super().__init__()
        if not 0<=depth<=21:raise ArithmeticError("unexpected local tree radius")
        self.radius=depth+1
        self.dist={}
        self.turn=[{} for _ in DELTAS]
        R=self.radius
        for a,b,c in product(range(-R,R+1),repeat=3):
            s=enc(a,b,c)
            self.dist[s]=abs(a)+abs(b)+abs(c)
            keys=((a,b,c),(-a,b,c),(b,a,c),(-b,a,c),(c,b,a),(-c,b,a))
            for w,k in zip(self.turn,keys):w[s]=enc(*k)
        self._tree=lru_cache(maxsize=180000)(self._uncached)

    def add(self,point,holes,depth):
        if not 0<=depth<self.radius:raise ArithmeticError("depth exceeds local coordinate capacity")
        p,q,r=point
        key=tuple(sorted(enc(a-p,b-q,c-r) for a,b,c in holes
                         if abs(a-p)+abs(b-q)+abs(c-r)<=depth+1))
        return self._tree(depth,key)

    def _uncached(self,depth,holes):
        ds=[i for i,d in enumerate(DELTAS) if CENTER+d not in holes]
        if not ds or not depth:
            sig=(0,len(ds))
        else:
            mid=bisect_left(holes,CENTER)
            allholes=holes[:mid]+(CENTER,)+holes[mid:]
            dist=self.dist
            subs=[]
            for i in ds:
                delta=DELTAS[i]; move=self.turn[i]
                nexts=tuple(sorted(move[key-delta] for key in allholes if dist.get(key-delta,1000)<=depth))
                subs.append(self._tree(depth-1,nexts))
            sig=(1,*sorted(subs))
        idx=self.key.get(sig)
        if idx is None:
            idx=self.key[sig]=len(self.shapes)
            self.shapes.append(sig)
        return idx

    def summarize(self):
        bins=defaultdict(list)
        level=[]
        for i,sh in enumerate(self.shapes):
            if sh[0]==0:
                bins[(0,sh[1])].append((i,))
                level.append(0)
            else:
                ch=sh[1:]
                h=max(level[j] for j in ch)+1
                level.append(h)
                bins[(h,len(ch))].append((i,*ch))
        self.groups=[(k,np.asarray(v,dtype=np.intp)) for k,v in sorted(bins.items())]
        self.depth_level=len(level)

    def freeze(self):
        self.summarize()
        self.frozen_size=len(self.shapes)
        self.shapes.clear()
        self.key.clear()
        self.dist.clear()
        for k in self.turn:k.clear()
        self._tree.cache_clear()
        return self.frozen_size

    def eval(self,start,stop,stride=1):
        size=getattr(self,"frozen_size",len(self.shapes))
        if getattr(self,"depth_level",-1)!=size:
            self.summarize()
        n=np.arange(start,stop,stride,dtype=np.int64)
        d=TGRID-n
        dm=d*MASS;dm2=dm*MASS
        lo=np.empty((size,len(n)),dtype=np.int64)
        hi=np.empty_like(lo)
        for (lev,deg),rows in self.groups:
            if not lev:
                idx=rows[:,0]
                lo[idx]=dm2//(dm+deg*n*MASS)
                hi[idx]=MASS
            else:
                for start in range(0,len(rows),1024):
                    idx=rows[start:start+1024]
                    es=idx[:,1:]
                    a=dm+n*hi[es].sum(axis=1)
                    b=dm+n*lo[es].sum(axis=1)
                    lo[idx[:,0]]=dm2//a
                    hi[idx[:,0]]=(dm2+b-1)//b
        return lo,hi



"""Certified conditional insertion plans for the remaining short-cycle orbits."""
from collections import Counter
from functools import lru_cache
from itertools import permutations, product
import numpy as np

PERS=tuple(permutations((0,1,2)))

def orbit(pattern):
    mins=tuple(map(min,zip(*pattern)))
    norm=tuple(sorted(tuple(a-b for a,b in zip(v,mins)) for v in pattern))
    return normalized_orbit(norm)

@lru_cache(maxsize=60000)
def normalized_orbit(pattern):
    width=tuple(map(max,zip(*pattern)))
    axis=tuple(sorted(width))
    vals=[]
    for perm in PERS:
        if tuple(width[i] for i in perm)!=axis:continue
        for signs in product(*[(0,1) if axis[i] else (0,) for i in range(3)]):
            vals.append(tuple(sorted(tuple(axis[j]-v[i] if signs[j] else v[i]
                                           for j,i in enumerate(perm)) for v in pattern)))
    return min(vals)


def standard_orbits():
    return [
       orbit(((0,0,0),(1,0,0))),
       orbit(tuple(product(range(2),range(2),range(1)))),
       orbit(tuple(product(range(3),range(2),range(1)))),
       orbit(tuple(v for v in product(range(2),repeat=3) if v not in {(1,1,0),(1,1,1)})),
       orbit(tuple(product(range(4),range(2),range(1)))),
       orbit(tuple(product(range(2),repeat=3))),
    ]

def generic_plans(generate_cycles,nbr,T=4.0,limit=10,verbose=True,extra_sets=None):
    bases={v:i for i,v in enumerate(standard_orbits())}
    needed=Counter()
    for n in range(6,limit+1,2):
        if n<=10 or extra_sets is None:
            for cyc in generate_cycles(n):
                shape=orbit(cyc)
                if shape not in bases:needed[shape]+=1
        else:
            for points,num in extra_sets(n,nbr,verbose=verbose):
                shape=orbit(points)
                if shape not in bases:needed[shape]+=num
    if verbose:print("extra shape orbits",Counter(map(len,needed)), "cycle counts",sum(needed.values()),flush=True)
    ops=[]  # operation is (parent plan id, covered set, endpoints of edge)
    APPROX=(.13,.025,.005,.007,.001,.0016)

    @lru_cache(maxsize=50000)
    def best(s):
        if s in bases:return bases[s],APPROX[bases[s]]
        if len(s)<=2:return None,0.
        full=set(s)
        exterior={x:[u for u in nbr(x) if u not in full] for x in s}
        us=set(u for row in exterior.values() for u in row)
        mark={u:1/(1+T*sum(v not in full for v in nbr(u))/(1+5*T)) for u in us}
        mixes={x:sum(mark[u] for u in exterior[x]) for x in s}
        chosen=None
        value=0.
        for x in s:
            for y in nbr(x):
                if x>=y or y not in full:continue
                parent,p=best(orbit(tuple(sorted(full-{x,y}))))
                if parent is None:continue
                # The pair sum factorizes: competitors of opposite-parity
                # endpoints are distinct. These numbers only prioritize plans.
                h=1/(1+1/T+mixes[x]+mixes[y]+T*mixes[x]*mixes[y])
                if p*h>value:
                    value=p*h
                    chosen=(parent,s,x,y)
        if chosen is None:return None,0.
        id=6+len(ops);ops.append(chosen)
        return id,value

    selected={}
    for shape,multiplicity in needed.items():
        id,_=best(shape)
        if id is None:raise ArithmeticError("cannot tile a cycle vertex set")
        selected[id]=multiplicity
    keep=set()
    def save(i):
        if i>=6 and i not in keep:
            keep.add(i)
            save(ops[i-6][0])
    for i in selected:save(i)
    renumber={i:i for i in range(6)}
    new=[]
    for i,rec in enumerate(ops,6):
        if i in keep:
            renumber[i]=6+len(new)
            p,full,x,y=rec
            new.append((renumber[p],full,x,y))
    counts=sorted((renumber[i],m) for i,m in selected.items())
    if verbose:print("used insertions",len(new),flush=True)
    return new,counts

def insertion_tables(ops, bank_class, nbr,MASS,grid,depth=4,verbose=True,upper_refined=True,stride=1):
    TGRID=grid//stride
    if TGRID*stride!=grid or grid*MASS*MASS + 7*grid*MASS >= 2**63:
        raise ArithmeticError("insertion endpoint arithmetic overflows int64")
    bank=bank_class()
    roots=[]
    for _p,s,x,y in ops:
        B=set(s)
        xx=[u for u in nbr(x) if u not in B]
        yy=[v for v in nbr(y) if v not in B]
        dd=max(3,depth-2) if len(s)>12 else depth
        r={u:bank.add(u,B,dd) for u in xx+yy}
        pr=[]
        for u in xx:
            for v in yy:
                if u==v:raise ArithmeticError("two competitors unexpectedly share a vertex")
                pr.append((r[u],bank.add(v,B|{u},dd),r[v],bank.add(u,B|{v},dd),characterize(u,v,B,nbr)))
        roots.append((list(r.values()),pr))
    if verbose:print("insertion tree shapes",len(bank.shapes),"depth",depth,flush=True)
    size=bank.freeze() if hasattr(bank,"freeze") else len(bank.shapes)
    batch=max(3,min(64,6_000_000//size))
    tables=np.zeros((len(ops),TGRID),dtype=np.int64)
    for i in range(1,TGRID-1,batch):
        j=min(i+batch,TGRID-1)
        _,hi=bank.eval(i*stride,j*stride+1,stride)
        n=np.arange(i,j,dtype=np.int64)
        d=TGRID-n
        for answer,(single,pairs) in zip(tables,roots):
            f=MASS+(d*MASS+n-1)//n
            if single:f+=np.sum(hi[single,:-1],axis=0)
            for u,a,v,b,cap in pairs:
                den=(d-1)*MASS
                # At any t in the bin, t*m(t) ≤ U at the right endpoint,
                # and m(t) ≤ U at the left. Use either vacancy factorization.
                p=((n+1)*hi[u,1:]*hi[a,:-1]+den-1)//den
                q=((n+1)*hi[v,1:]*hi[b,:-1]+den-1)//den
                np.minimum(p,q,out=p)
                if upper_refined:np.minimum(p,pair_caps(*cap,MASS,TGRID)[i+1:j+1],out=p)
                f+=p
            answer[i:j]=MASS*MASS//f
    return tables

def cumulative_table(values, ab, width):
    """Use exact sparse range minima, on only the distinct activity ranges."""
    left,right=np.divmod(ab,width)
    level_exponents=np.array([(int(v).bit_length()-1) for v in right+1-left],dtype=np.intp)
    selected=np.empty((values.shape[0],len(ab)),dtype=np.int32)
    for k in range(int(level_exponents.max())+1):
        choose=(level_exponents==k)
        selected[:,choose]=np.minimum(values[:,left[choose]],values[:,right[choose]+1-(1<<k)])
        if k<int(level_exponents.max()):
            values=np.minimum(values[:,:-(1<<k)],values[:,(1<<k):])
    return selected

def extra_cycles_probability(base, bins_low, bins_high, get_cycles, nbr, banc, MASS, TGRID, limit=10, depth=4, verbose=True,extra_sets=None,embedded=False,stride=1):
    ops,cnts=generic_plans(get_cycles,nbr,limit=limit,verbose=verbose,extra_sets=extra_sets)
    small=TGRID//stride
    lookup,idx=np.unique((bins_low.astype(np.int64)//stride)*small+bins_high//stride,return_inverse=True)
    if verbose:print("distinct activity ranges",len(lookup),flush=True)
    tab=cumulative_table(insertion_tables(ops,banc,nbr,MASS,TGRID,depth=depth,verbose=verbose,stride=stride),lookup,small)
    kmax=sum(m for _,m in cnts)
    probability_cap=MASS//24
    if kmax*probability_cap**2>=2**63:
        raise ArithmeticError("extra cycle sum exceeds safe int64 arithmetic")
    counts=dict(cnts)
    if embedded:
        maps,fac,block=embedding_backend(base,ops,lookup,banc,nbr,MASS,TGRID,depth,verbose,stride)
    else:
        maps={}
    extra=np.zeros(len(idx),dtype=np.int64)
    last={}
    for k,(p,_,__,___) in enumerate(ops,6):
        last[p]=k
    for i in range(0,len(idx),4096):
        j=min(i+4096,len(idx));sb=idx[i:j]
        ps={p:v[i:j].astype(np.int64,copy=False) for p,v in enumerate(base[:6])}
        t=np.zeros(j-i,dtype=np.int64)
        for ix,(parent,s,x,y) in enumerate(ops,6):
            h=tab[ix-6,sb].astype(np.int64,copy=False)
            v=np.minimum(probability_cap,ps[parent]*h//MASS)
            if ix in maps:
                src,sup,spec=maps[ix]
                w=block[src,sup][i:j].astype(np.int64,copy=True)
                for z in spec:
                    w=np.minimum(probability_cap,w*fac[z,sb]//MASS)
                v=np.maximum(v,np.minimum(probability_cap,w))
            m=counts.get(ix,0)
            if m:t+=m*v*v
            if ix in last:ps[ix]=v
            if last.get(parent)==ix:del ps[parent]
        extra[i:j]=t
    return extra


"""Count cycle covered sets by a split at the middle vertex of the marked-edge path."""
from collections import defaultdict,Counter

def midway_counts(length,nbr,origin=(0,0,0),target=(1,0,0),verbose=False):
    if length<4 or length%2:raise ArithmeticError("need an even simple cycle")
    a=(length-2)//2
    b=length-1-a
    off=b+2
    width=2*off+1
    bits={}
    xyz={}
    def bit(p):
        r=bits.get(p)
        if r is None:
            x,y,z=p
            if not all(-off<=v<=off for v in p):
                raise ArithmeticError("point exceeds cycle mask origin range")
            number=((x+off)*width+(y+off))*width+z+off
            r=bits[p]=1<<number
            xyz[number]=p
        return r

    def walks(start,other,k):
        layer=defaultdict(list)
        def claim(v,mask,left):
            if not left:
                layer[v].append(mask)
            else:
                for w in nbr(v):
                    if w!=other:
                        t=bit(w)
                        if not mask&t:
                            claim(w,mask|t,left-1)
        claim(start,bit(start),k)
        return layer

    first=walks(origin,target,a)
    second=walks(target,origin,b)
    if verbose:print("midpoint path counts",length,sum(map(len,first.values())),sum(map(len,second.values())),flush=True)
    for tip,LL in first.items():
        RR=second.get(tip)
        if RR is None:continue
        k=bit(tip)
        masks=Counter()
        for l in LL:
            for r in RR:
                if l&r==k:
                    masks[l|r]+=1
        for m,n in masks.items():
            vertices=[]
            while m:
                key=m&-m
                vertices.append(xyz[key.bit_length()-1])
                m^=key
            if len(vertices)!=length:
                raise ArithmeticError("midpoint set-size mismatch")
            yield tuple(vertices),n



"""Count cycles in a certified subset of compact marked-edge shape classes."""
from functools import lru_cache
from itertools import permutations,product

def rotations_per_shape(shape):
    vals=set()
    for order in permutations((0,1,2)):
        for signs in product((-1,1),repeat=3):
            trans=tuple(tuple(x[j]*sgn for j,sgn in zip(order,signs)) for x in shape)
            mins=tuple(map(min,zip(*trans)))
            vals.add(tuple(sorted(tuple(a-b for a,b in zip(v,mins)) for v in trans)))
    return len(vals)

def hamiltonian(shape,nbr):
    n=len(shape)
    deck={v:i for i,v in enumerate(shape)}
    adj=[sum(1<<deck[w] for w in nbr(v) if w in deck) for v in shape]
    if any(s.bit_count()<2 for s in adj):return 0
    full=(1<<n)-1
    @lru_cache(maxsize=40000)
    def count(last,used):
        if used==full:return int(bool(adj[last]&1))
        pool=full^used
        # A remaining vertex eventually needs two neighbors in the suffix,
        # one of which can be the final return to vertex 0.
        possible=pool|(1<<last)|1
        w=pool
        while w:
            b=w&-w
            if (adj[b.bit_length()-1]&possible).bit_count()<2:return 0
            w^=b
        cand=adj[last]&pool
        s=0
        while cand:
            bit=cand&-cand
            s+=count(bit.bit_length()-1,used|bit)
            cand^=bit
        return s
    count0=count(0,1)
    count.cache_clear()
    if count0%2:raise ArithmeticError("odd directed Hamiltonian cycle count")
    return count0//2

def extend_orbits(S,nbr,orbit):
    made=set()
    for s in S:
        blocked=set(s)
        # Expand by the far side of a coordinate plaquette whose near side is
        # an edge of this set. A new disjoint dimer keeps the set tileable.
        for a in s:
            for b in nbr(a):
                if a>=b or b not in blocked:continue
                diff=tuple(y-x for x,y in zip(a,b))
                for x in nbr(a):
                    if x in blocked:continue
                    y=tuple(u+v for u,v in zip(x,diff))
                    if y in blocked:continue
                    # The shift must be perpendicular to the old edge.
                    if sum((u-v)*w for u,v,w in zip(x,a,diff))!=0:continue
                    made.add(orbit(s+(x,y)))
    return made

def grown_cycle_counts(base,n,nbr,orbit,verbose=False,cap=2800):
    # Start with certified eight-site blocks; one step adds a disjoint pair.
    S=set(x for x in base if len(x)==8)
    for k in range(10,n+1,2):
        S=extend_orbits(S,nbr,orbit)
        if len(S)>cap:
            def quality(shape):
                bits=set(shape)
                deg=sum(sum(v in bits for v in nbr(w)) for w in shape)
                width=tuple(1+i-j for i,j in zip(map(max,zip(*shape)),map(min,zip(*shape))))
                volume=width[0]*width[1]*width[2]
                return (-deg,volume,shape)
            S=set(sorted(S,key=quality)[:cap])
        if verbose:print("compact shape classes",k,len(S),flush=True)
    for s in sorted(S):
        h=hamiltonian(s,nbr)
        if not h:continue
        co=h*n*rotations_per_shape(s)
        if co%3:raise ArithmeticError("axis symmetry did not give an integer marked-edge count")
        yield s,co//3



"""Optional bounds from embedding a short-cycle vertex set in a reflected block."""
from itertools import combinations,permutations,product
from functools import lru_cache
import numpy as np

HALF_SCORES=(0,0,.0035,.005,.0017,.0024)

def support_of_face(face,nbr):
    if not any(y in face for x in face for y in nbr(x)):
        return 0
    for x in face:
        directions=[tuple(v-u for u,v in zip(x,y)) for y in nbr(x) if y in face]
        for u,v in combinations(directions,2):
            if sum(a*b for a,b in zip(u,v))==0 and tuple(a+b+c for a,b,c in zip(x,u,v)) in face:
                return 2
    return 1

def block_library(nbr):
    specs={}
    for src,h in enumerate(standard_orbits()):
        if not 2<=src<=5:continue
        for k in range(3):
            extents=[v[k] for v in h]
            for sign,bound in [(1,max(extents)),(-1,min(extents))]:
                face={v for v in h if v[k]==bound}
                strength=support_of_face(face,nbr)
                rest=tuple(v[:k]+(2*bound+sign-v[k],)+v[k+1:] for v in h)
                B=orbit(h+rest)
                specs.setdefault(B,set()).add((src,strength))
    for src,shape in enumerate(standard_orbits()):
        if src in (4,5):
            specs.setdefault(shape,set()).add((src,-1))
    return specs

def orientations(B):
    out=set()
    for order in permutations((0,1,2)):
        for signs in product((-1,1),repeat=3):
            transformed=tuple(tuple(sign*v[i] for sign,i in zip(signs,order)) for v in B)
            mins=tuple(map(min,zip(*transformed)))
            out.add(tuple(sorted(tuple(a-b for a,b in zip(v,mins)) for v in transformed)))
    return sorted(out)

def insertion_key(covered,x,y):
    vals=[]
    target=tuple(sorted((abs(a-b) for a,b in zip(x,y)),reverse=True))
    for a,b in ((x,y),(y,x)):
        delta=tuple(v-u for u,v in zip(a,b))
        for order in permutations((0,1,2)):
            if tuple(abs(delta[i]) for i in order)!=target:continue
            for signs in product(*[(1,) if delta[i]>0 else (-1,) if delta[i]<0 else (-1,1) for i in order]):
                rot=tuple(sorted(tuple(k*(v[i]-a[i]) for i,k in zip(order,signs)) for v in covered))
                vals.append(rot)
    return (target,min(vals))

def estimate(key,nbr,T=10.):
    y,F=key
    x=(0,0,0)
    H=set(F)
    l=[n for n in nbr(x) if n not in H]
    r=[n for n in nbr(y) if n not in H]
    m={v:1/(1+T*sum(w not in H for w in nbr(v))) for v in l+r}
    return int(sum(y)==1)+1/T+sum(m.values())+T*sum(m[u]*m[v] for u in l for v in r)

def locate_covers(ops,nbr,verbose=True):
    depots=block_library(nbr)
    entries=[]
    for B,opts in depots.items():
        for orient in orientations(B):
            entries.append((orient,set(orient),tuple(map(max,zip(*orient))),sorted(opts)))
    states=[]
    ids={}
    plans={}
    for i,(_parent,V,_x,_y) in enumerate(ops,6):
        if len(V)<6:continue
        V0=V[0]
        dims=tuple(k-j for j,k in zip(map(min,zip(*V)),map(max,zip(*V))))
        best=None
        have=0.
        for b,bb,exts,opts in entries:
            if not(len(V)<=len(b)<=len(V)+4) or any(a>c for a,c in zip(dims,exts)):
                continue
            for anchor in b:
                delta=tuple(y-x for x,y in zip(V0,anchor))
                vv={tuple(x+y for x,y in zip(v,delta)) for v in V}
                if not vv.issubset(bb):continue
                missing=bb-vv
                if not missing:
                    ways=[()]
                elif len(missing)==2:
                    x,y=sorted(missing)
                    ways=[((x,y),)] if (sum(x)-sum(y))%2 else []
                else:
                    odd=sorted(x for x in missing if sum(x)%2)
                    even=sorted(y for y in missing if sum(y)%2==0)
                    ways=[]
                    if len(odd)==len(even)==2:
                        for y0,y1 in (even,even[::-1]):
                            a,c=(odd[0],y0),(odd[1],y1)
                            ways.extend(((a,c),(c,a)))
                for way in ways:
                    ctx=[]
                    aa=set(vv)
                    for x,y in way:
                        aa.update((x,y))
                        ctx.append(insertion_key(aa,x,y))
                    grow=1.
                    for k in ctx:grow*=estimate(k,nbr)
                    for src,support in opts:
                        s=(HALF_SCORES[src] if support==-1 else HALF_SCORES[src]**2/(.86-.12*support))*grow
                        if s>have:have=s;best=(src,support,tuple(ctx))
        if best is not None:
            source,support,ctx=best
            z=[]
            for c in ctx:
                j=ids.setdefault(c,len(states))
                if j==len(states):states.append(c)
                z.append(j)
            plans[i]=(source,support,tuple(z))
    if verbose:print("reflected block shapes",len(depots),"chosen covers",len(plans),"extension contexts",len(states),flush=True)
    return plans,states

def additional_factors(states,bank_class,nbr,MASS,grid,depth=5,verbose=True,stride=1):
    TGRID=grid//stride
    if TGRID*stride!=grid or grid*MASS*MASS+7*grid*MASS>=2**63:raise ArithmeticError("invalid extension grid")
    bank=bank_class()
    x=(0,0,0)
    roots=[]
    for y,s in states:
        adj=int(sum(y)==1)
        B=set(s)
        xx=[u for u in nbr(x) if u not in B]
        yy=[v for v in nbr(y) if v not in B]
        r={u:bank.add(u,B,depth) for u in xx+yy}
        pp=[]
        for u in xx:
            for v in yy:
                if u==v:raise ArithmeticError("non-bipartite neighbor list")
                pp.append((r[u],bank.add(v,B|{u},depth),r[v],bank.add(u,B|{v},depth),v in set(nbr(u))))
        roots.append((list(r.values()),pp,adj))
    if verbose:print("embedded extension tree shapes",len(bank.shapes),flush=True)
    if not states:return np.empty((0,TGRID),dtype=np.int64)
    size=bank.freeze() if hasattr(bank,"freeze") else len(bank.shapes)
    batch=max(3,min(64,6_000_000//size))
    tables=np.array([np.full(TGRID,MASS*adj,dtype=np.int64) for _,_,adj in roots])
    for i in range(0,TGRID-1,batch):
        j=min(i+batch,TGRID-1)
        lo,_=bank.eval(i*stride,j*stride+1,stride)
        n=np.arange(i,j,dtype=np.int64);d=TGRID-n
        for answer,(single,pairs,adj) in zip(tables,roots):
            f=MASS*adj+(d-1)*MASS//(n+1)
            if single:f+=np.sum(lo[single,1:],axis=0)
            for u,a,v,b,adj in pairs:
                p=n*lo[u,:-1]*lo[a,1:]//(d*MASS)
                q=n*lo[v,:-1]*lo[b,1:]//(d*MASS)
                f+=enhance_pair_lower(np.maximum(p,q),n,d,lo[u,:-1],lo[u,1:],lo[v,:-1],lo[v,1:],adj,MASS)
            answer[i:j]=np.minimum(64*MASS,f)
    return tables

def reflected_lowers(base,MASS):
    # Base slots: q, a, c_R, c_C, b_R, b_C, F_3, F_4 (all lower).
    q,a,cr,cc,br,bc,f3,f4=(np.asarray(x,dtype=np.int64) for x in base)
    one=MASS-q
    pair=MASS-2*q+a
    four=MASS-4*q+6*a
    rb=a*a//pair
    cb=a*a//four
    prov=[rb*f4//MASS,cb*f3//MASS,rb,cb]
    actual=[cr,cc,br,bc]
    out={(4,-1):br,(5,-1):bc}
    for k in range(4):
        simple=actual[k]*actual[k]//one
        for sup,den in enumerate((one,pair,four)):
            out[k+2,sup]=np.maximum(simple,prov[k]*prov[k]//den)
    return out

def embedding_backend(base,ops,lookup,bank_class,nbr,MASS,TGRID,depth=5,verbose=True,stride=1):
    plans,states=locate_covers(ops,nbr,verbose=verbose)
    tab=additional_factors(states,bank_class,nbr,MASS,TGRID,depth,verbose,stride)
    factors=cumulative_table(tab,lookup,TGRID//stride) if states else tab
    return plans,factors,reflected_lowers(base,MASS)


"""Verify a cubic-lattice dimer entropy bound via conditional competition.

The earlier short-cycle/reflection structure is adapted from
https://github.com/lefttosolve2/open-math-agents/pull/227564.
"""
from fractions import Fraction
from itertools import combinations, product
import json
from math import isqrt

def extra_sets(length,nbr,verbose=False):
    if length<=12:
        yield from midway_counts(length,nbr,verbose=verbose)
    else:
        yield from grown_cycle_counts(standard_orbits(),length,nbr,orbit,verbose=verbose)
import numpy as np
import time, sys


ORIGIN = (0, 0, 0)
TARGET = (1, 0, 0)
CELLS = 262_144
SCALE = 6 * CELLS * 10**12
LOWER = "0.4456684"
UPPER = "0.4576"


def neighbors(point):
    for axis in range(3):
        for step in (-1, 1):
            yield point[:axis] + (point[axis] + step,) + point[axis + 1:]


def adjacent(left, right):
    return sum(abs(a - b) for a, b in zip(left, right)) == 1


def cycles_through_target(length):
    """Return the path from ORIGIN to TARGET before closing with their edge."""
    def visit(path):
        if sum(abs(x-y) for x,y in zip(path[-1],TARGET))>length-len(path):
            return
        if len(path) == length - 1:
            if adjacent(path[-1], TARGET):
                yield path + (TARGET,)
            return
        for point in neighbors(path[-1]):
            if point != TARGET and point not in path:
                yield from visit(path + (point,))

    yield from visit((ORIGIN,))


def alternating_matchings(cycle):
    length = len(cycle)
    for offset in (0, 1):
        yield tuple((cycle[i], cycle[(i + 1) % length])
                    for i in range(offset, length, 2))


def has_insertable_plaquette(cycle):
    for matching in alternating_matchings(cycle):
        for left, right in combinations(matching, 2):
            a, b = left
            c, d = right
            if not ((adjacent(a, c) and adjacent(b, d))
                    or (adjacent(a, d) and adjacent(b, c))):
                continue
            remaining = next(edge for edge in matching if edge not in (left, right))
            if all(any(adjacent(u, v) for v in left + right) for u in remaining):
                return True
    return False


def block_type(cycle):
    ranges = [range(min(column), max(column) + 1) for column in zip(*cycle)]
    shape = sorted(map(len, ranges))
    if shape == [1, 2, len(cycle) // 2]:
        return "rectangle"
    if shape == [2, 2, 2]:
        missing = set(product(*ranges)) - set(cycle)
        if not missing or adjacent(*missing):
            return "cube"
    return None


def count_blocks(length):
    counts = {"rectangle": 0, "cube": 0}
    for cycle in cycles_through_target(length):
        kind = block_type(cycle)
        if kind is None:
            continue
        if length == 6 and not has_insertable_plaquette(cycle):
            raise ArithmeticError("The selected six-cycle has no insertion certificate")
        counts[kind] += 1
    return counts


def plaquette_probability(q):
    c = SCALE - 2 * q
    root_bound = isqrt(c * c + 4 * q * q) + 1
    return 2 * q * q // (c + root_bound)


def insertion_probability(activity_numerator, activity_denominator):
    # Lower bound for an edge whose endpoints have at most four other neighbors.
    n, d = activity_numerator, activity_denominator
    return SCALE * n * d // (d * d + 9 * n * d + 16 * n * n)


def own_activity_lower(q):
    x_num, x_den = q, SCALE-6*q
    n,d=x_num,x_den
    for _ in range(3):
        # For a neighbor of a deleted vertex, one-step U and two-step L.
        K=monomer_multiplier(3,n,d)
        n,d=x_num*(SCALE*(d+5*n)+5*n*K),x_den*SCALE*(d+5*n)
    return n,d


def monomer_multiplier(k,n,d):
    # A vertex of degree at most 5, whose surviving neighbors have degree
    # at least k after deletion, has vacancy at least K/(1+5t).
    return SCALE + 5*k*n*n*SCALE//(d*d+(10+k)*n*d+25*n*n)


def extension_factor(j,n,d,K4,K3):
    return (SCALE+SCALE*d//n+2*j*K4*d//(d+5*n)
            +j*j*K4*K3*n*d//(SCALE*(d+5*n)**2))


def cell_bounds(q_lo, q_hi, four_cycles, six_cycles, eight_cycles, bounds):
    # Each probability here is rounded downward in units of 1/SCALE.
    a = plaquette_probability(q_lo)
    q_product_upper = q_hi * (SCALE - q_hi)
    left,right=bounds[2].indices(q_lo,q_hi,SCALE)
    if 6*q_hi == SCALE:
        insertion = 0
        n,d = 1,0
        t_lo=(1,0)
    else:
        t_lo = own_activity_lower(q_lo)
        if left*t_lo[1]>(TGRID-left)*t_lo[0]:
            t_lo=(left,TGRID-left)
        n,d = q_product_upper-four_cycles*a*a,(SCALE-6*q_hi)**2
        if right<TGRID and right*d<(TGRID-right)*n:
            n,d=right,TGRID-right

    cR=cC=rectangle=cube=0
    for _ in range(3):
        if d==0:
            insert=extra_blockers=0
            K4=K3=SCALE
            low=high=TGRID-1
        else:
            insert=min(insertion_probability(*t_lo),insertion_probability(n,d))
            K4=monomer_multiplier(4,*t_lo)
            K3=monomer_multiplier(3,*t_lo)
            extra_blockers=q_lo*d**2//(n+d)**2+q_lo*d**3//(n+d)**3
            low=min(TGRID-1,t_lo[0]*TGRID//(t_lo[0]+t_lo[1]))
            high=min(TGRID-1,n*TGRID//(n+d))
        f3=max(extension_factor(3,n,d,K4,K3),bounds[1].query(low,high)*SCALE//MASS)
        f4=max(extension_factor(4,n,d,K4,K3),bounds[0].query(low,high)*SCALE//MASS)
        fork=bounds[3].query(low,high)*SCALE//MASS
        side_extend=bounds[4].query(low,high)*SCALE//MASS
        support_constant=SCALE-4*q_lo
        for _ in range(3):
            support=SCALE-2*q_lo+a
            rectangle=max(rectangle,a*a//support)
            cube=max(cube,a*a//(support-extra_blockers),a*a//(support_constant+6*a))
            factor=4*f3-SCALE
            for _ in range(4):
                c=support_constant-factor*cube//SCALE
                triple=f3*cube//SCALE
                a_star=max(a,triple)
                if q_hi>triple and triple:
                    c-=2*triple**3//(q_hi*(q_hi-triple))
                cap=q_hi-2*a+(a*SCALE+side_extend-1)//side_extend
                if cap>0 and fork>SCALE:
                    single=(fork-SCALE)*triple//SCALE
                    c-=4*single*single//cap
                if c>=0 and a_star:
                    cube=max(cube,a_star*a_star//(c+6*a_star-2*triple*triple//a_star))
            # A conditional-variance split using the two crossing blockers
            # of a neighboring, parallel edge.
            triple = f3*cube//SCALE
            if 0<triple<q_lo:
                support_shift=SCALE-2*q_lo+triple
                c1=(q_lo-triple)**2//support_shift
                root=(c1+triple+isqrt((c1-triple)**2+4*triple**2))//2
                sep=triple+triple*support_shift//(q_lo-triple)
                new=max(a,min(root,sep))
                if new==a:break
                a=new
            else:break
        cR=max(cR,rectangle*f4//SCALE,a*insert//SCALE)
        cC=max(cC,cube*f3//SCALE,a*insert//SCALE)
        if not d:break
        rn=(four_cycles*a*a+six_cycles["rectangle"]*cR*cR+
            six_cycles["cube"]*cC*cC+eight_cycles["rectangle"]*rectangle*rectangle+
            eight_cycles["cube"]*cube*cube)
        nxt=q_product_upper-rn
        dd=(SCALE-6*q_hi)**2
        if nxt*d<n*dd and nxt>0:
            n,d=nxt,dd
        else:break

    if not d:
        low=high=TGRID-1
    else:
        low=min(TGRID-1,t_lo[0]*TGRID//(t_lo[0]+t_lo[1]))
        high=min(TGRID-1,n*TGRID//(n+d))
    pmin=(SCALE-6*q_lo)**2
    qmin=q_lo*(SCALE-q_lo)
    if d and qmin:
        den=d*qmin
        x_direct=max(0,SCALE-(SCALE*n*pmin+den-1)//den)
    else:x_direct=0
    return low,high,x_direct,q_lo,a,cR,cC,rectangle,cube,min(64*SCALE,f3),min(64*SCALE,f4)

def log_gap(cycle_sum,q_product_upper,extra=0):
    x = max(extra,SCALE * cycle_sum // q_product_upper)
    if not 0 <= x < SCALE:
        raise ArithmeticError("Invalid lower bound for the cycle sum divided by Q")

    power = x
    total = 0
    for k in range(1, 9):
        total += power // k
        power = power * x // SCALE
    return total


def main():
    four_cycles = sum(1 for _ in cycles_through_target(4))
    six_cycles = count_blocks(6)
    eight_cycles = count_blocks(8)
    if (four_cycles != 4 or six_cycles != {"rectangle": 12, "cube": 24}
            or eight_cycles != {"rectangle": 16, "cube": 16}):
        raise ArithmeticError("Unexpected lattice cycle counts")

    step = SCALE // (6 * CELLS)
    depth,length,idepth=10,14,5
    t0=time.monotonic()
    b = block_extension_tables(depth,verbose=True)
    print("block tables elapsed",time.monotonic()-t0,flush=True)
    low=np.empty(CELLS,dtype=np.int32)
    high=np.empty_like(low)
    highprob=np.empty((6,CELLS),dtype=np.int64)
    mprob=np.empty((8,CELLS),dtype=np.int32)
    x_direct=np.empty(CELLS,dtype=np.int64)
    for i in range(CELLS):
        l,h,xdir,*p=cell_bounds(i*step,(i+1)*step,four_cycles,six_cycles,eight_cycles,b)
        if not all(0<=v<=SCALE for v in p[:6]):
            raise ArithmeticError("probability bound out of range")
        low[i]=l;high[i]=h
        highprob[:,i]=p[:6]
        x_direct[i]=xdir
        mprob[:,i]=[v*MASS//SCALE for v in p]
    print("cell bounds elapsed",time.monotonic()-t0,flush=True)
    cyclesum=extra_cycles_probability(mprob,low,high,cycles_through_target,nbr,lambda:FastShapeBank(idepth),MASS,TGRID,length,idepth,extra_sets=extra_sets,embedded=True,stride=4)
    print("cycle plans elapsed",time.monotonic()-t0,flush=True)
    gap_sum=0
    zsum=0
    ndir=0
    before_direct=0
    for i in range(CELLS):
        _,a,rc,cc,r,c=map(int,highprob[:6,i])
        con=four_cycles*a*a+six_cycles["rectangle"]*rc*rc+six_cycles["cube"]*cc*cc
        con+=eight_cycles["rectangle"]*r*r+eight_cycles["cube"]*c*c
        q_hi=(i+1)*step
        Q=q_hi*(SCALE-q_hi)
        c_all=con+int(cyclesum[i])*SCALE*SCALE//(MASS*MASS)
        plain=log_gap(c_all,Q)
        added=log_gap(c_all,Q,int(x_direct[i]))
        gap_sum+=added
        before_direct+=plain
        ndir+=added>plain
        zsum+=log_gap(con,Q)
    print("direct vacancy gain diagnostic",float(Fraction(gap_sum-before_direct,2*CELLS*SCALE)), "cells",ndir,flush=True)
    print("extra gain diagnostic",float(Fraction(gap_sum-zsum,2*CELLS*SCALE)),flush=True)
    z = Fraction(1829, 4421)
    tree_entropy = sum(z**k / k for k in range(1, 64, 2))
    lower_bound = tree_entropy + Fraction(gap_sum, 2 * CELLS * SCALE)
    print("Approx diagnostic only",float(lower_bound))
    if lower_bound < Fraction(LOWER):
        raise ArithmeticError("The integer certificate falls below the claimed bound")

    print(json.dumps({"interval": [LOWER, UPPER]}))


if __name__ == "__main__":
    main()
