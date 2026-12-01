"""Certified record-subset search for a paired AP gap with integer case weights.

Positive integer weights are bootstrap multiplicities. A changed record changes
all its copies. Cost is the number of distinct represented records changed.
"""
import numpy as np
from decimal import Decimal

SCALE = 10**9


def ranks_at_threshold(a, w):
    _, inverse = np.unique(a, return_inverse=True)
    counts = np.bincount(inverse, weights=w).astype(np.int64)
    return np.cumsum(counts[::-1])[::-1][inverse]


def weighted_ap(a, y, w):
    _, i = np.unique(a, return_inverse=True)
    p = np.bincount(i, weights=w*y)[::-1]
    n = np.bincount(i, weights=w)[::-1]
    t = n.cumsum()
    return float((p*(p.cumsum()/np.maximum(1,t))).sum()/p.sum())


def coefficients(a, core, cand, w, scale=SCALE):
    r = ranks_at_threshold(a,w)
    rc, rp = r[cand], r[core]
    wc, wp = w[cand], w[core]
    order = np.argsort(rp)
    rp, wp = rp[order], wp[order]
    prefix = np.r_[0,wp.cumsum()]
    t0 = prefix[rp.searchsorted(rp,side="right")]
    tc = prefix[rp.searchsorted(rc,side="right")]
    upper = []
    for extra in (0,1):
        ip = (scale + extra*(rp-1))//rp
        ic = (scale + extra*(rc-1))//rc
        base = int((wp*t0*ip).sum())
        tail = np.r_[(wp*ip)[::-1].cumsum()[::-1],0]
        single = wc * (ic*(tc+wc)+tail[rp.searchsorted(rc,side="left")])
        pair = wc[:,None]*wc[None,:]*(rc[None,:]<=rc[:,None])*ic[:,None]
        pair = pair+pair.T
        np.fill_diagonal(pair,0)
        upper.append((base,single,pair))
    return upper


def value_at(q, chosen):
    base,lin,pair=q
    if len(chosen)==0:
        return int(base)
    ids=np.asarray(chosen,dtype=int)
    return int(base+lin[ids].sum()+pair[np.ix_(ids,ids)].sum()//2)


def top_rows(pair):
    n=len(pair)
    rows=pair[~np.eye(n,dtype=bool)].reshape(n,n-1)
    return np.sort(rows,axis=1)[:,::-1]


def all_bounds(q):
    b,v,p=q
    n=len(v)
    if not n:
        return [int(2*b)]
    sums=np.c_[np.zeros(n,dtype=np.int64),top_rows(p).cumsum(axis=1)]
    return [int(2*b)]+[int(2*b+np.partition(2*v+sums[:,k-1],n-k)[-k:].sum()) for k in range(1,n+1)]


def restrict(q, include, keep):
    b,v,p=q
    return value_at(q,include),(v+p[:,include].sum(axis=1))[keep],p[np.ix_(keep,keep)]


def check_size(lo,hi,k,limit):
    """Search a single size. A node limit gives an explicit undetermined result."""
    visits=0
    def walk(lo,hi,k,orig,chosen):
        nonlocal visits
        while True:
            visits+=1
            if visits>limit:
                return 'unknown',None
            n=len(orig)
            if k==0 or k==n:
                ids=np.arange(k)
                if value_at(hi,ids)<=0:
                    return 'impossible',None
                if value_at(lo,ids)>0:
                    return 'witness',chosen+orig[ids].tolist()
                return 'unknown',None
            b,v,p=hi
            if k>1:
                rows=top_rows(p)[:,:k-1].sum(axis=1)
            else:
                rows=np.zeros(n,dtype=np.int64)
            scores=2*v+rows
            order=np.argsort(scores,kind='stable')[::-1]
            top,rest=order[:k],order[k:]
            cap=int(2*b+scores[top].sum())
            if cap<=0:
                return 'impossible',None
            if value_at(lo,top)>0:
                return 'witness',chosen+orig[top].tolist()
            forbidden=rest[cap-scores[top[-1]]+scores[rest]<=0]
            mandatory=top[cap-scores[top]+scores[rest[0]]<=0]
            if len(forbidden) or len(mandatory):
                mask=np.ones(n,bool)
                mask[forbidden]=mask[mandatory]=False
                lo,hi=restrict(lo,mandatory,mask),restrict(hi,mandatory,mask)
                chosen=chosen+orig[mandatory].tolist()
                orig=orig[mask]
                k-=len(mandatory)
                continue
            # Try the strongest relaxed inclusion; paired inequalities justify pruning only.
            first=top[0]
            mask=np.arange(n)!=first
            outcomes=[]
            for inc in (np.array([first]),np.array([],dtype=int)):
                ans,found=walk(restrict(lo,inc,mask),restrict(hi,inc,mask),
                               k-len(inc),orig[mask],chosen+orig[inc].tolist())
                if ans=='witness':
                    return ans,found
                outcomes.append(ans)
            return ('impossible' if all(v=='impossible' for v in outcomes) else 'unknown'),None
    ans,ids=walk(lo,hi,k,np.arange(len(hi[1])),[])
    return ans,ids,visits


def analyze(a,b,core,candidate,weights=None,delta=0,orientation=None,limit=2000,detail=False,scale=SCALE):
    """If orientation is explicit, seek orientation*(AP(a)-AP(b)) >0, or >= delta if delta>0."""
    a,b,core,candidate=map(np.asarray,(a,b,core,candidate))
    w=np.ones(len(a),dtype=np.int64) if weights is None else np.asarray(weights,dtype=np.int64)
    if (w<0).any() or w.shape!=a.shape:
        raise ValueError("Invalid multiplicities")
    y=core.astype(bool)&(w>0)
    c=candidate.astype(bool)&~y&(w>0)
    rows=np.flatnonzero(c)
    base_count=int(w[y].sum())
    out=dict(n_weighted=int(w.sum()),base_count=base_count,eligible=len(rows),eligible_weight=int(w[c].sum()),lower=None,upper=None)
    if not base_count:
        return dict(out,status='no_base',original_gap=None)
    gap=weighted_ap(a,y,w)-weighted_ap(b,y,w)
    if orientation is None:
        if abs(gap)<1e-13:
            return dict(out,status='initial_tie',original_gap=gap)
        orientation=1 if gap<0 else -1
    if orientation not in (-1,1):
        raise ValueError('orientation must be -1 or 1')
    out.update(original_gap=gap,orientation=orientation)
    if not len(rows):
        return dict(out,status='no_eligible' if gap*orientation <= 0 else 'initially_opposite')
    # Ensure the integer products are within int64 even for unusual call inputs.
    if 8*(base_count+int(w[c].sum()))**2*scale>=np.iinfo(np.int64).max:
        raise OverflowError("Use arbitrary precision arithmetic for this case")
    target=Decimal(str(delta))*scale
    if target!=target.to_integral_value() or target<0:
        raise ValueError('delta must be nonnegative and multiple of 1e-9')
    ds=int(target)
    aa,bb=(a,b) if orientation==1 else (b,a)
    ac,bc=coefficients(aa,y,c,w,scale),coefficients(bb,y,c,w,scale)
    bounds=[]
    for j in (0,1):
        const,lin,pair=[u-v for u,v in zip(ac[j],bc[1-j])]
        # For inclusive margin, floor and ceil are integers: q>=0 iff q+1>0
        # at the level of an integer bound. With ds=0 the sign is strictly positive.
        bounds.append((const-ds*base_count+int(ds>0),lin-ds*w[c],pair))
    lo,hi=bounds
    caps=all_bounds(hi)
    if detail:
        out.update(twice_shifted_upper=caps,scale=scale)
    if lo[0]>0:
        return dict(out,status='initially_opposite',lower=0,upper=0)
    if hi[0]>0:
        return dict(out,status='initial_precision_ambiguous')
    possible=np.flatnonzero(np.array(caps)>0)
    if not len(possible):
        return dict(out,status='impossible',max_shifted_upper=int(max(caps)))
    # Greedy is only a sufficient construction. Certify earlier sizes separately.
    chosen=[]; free=np.ones(len(rows),bool)
    gain=lo[1].copy()
    val=lo[0]
    witness=None
    for k in range(1,len(rows)+1):
        ids=np.flatnonzero(free)
        j=int(ids[np.argmax(gain[ids])])
        val+=gain[j]
        chosen.append(j);free[j]=False
        if val>0:
            witness=chosen.copy()
            break
        gain+=lo[2][:,j]
    lb=len(rows)+1
    traces=[]
    for s in possible:
        k=int(s)
        if witness is not None and k>=len(witness):
            lb=len(witness)
            break
        state,ids,nodes=check_size(lo,hi,k,limit)
        traces.append([k,state,nodes])
        if state=='witness':
            witness=ids
            lb=k
            break
        if state=='unknown':
            lb=k
            break
    if detail:
        out['refinements']=traces
    if lb>len(rows):
        return dict(out,status='impossible',max_shifted_upper=int(max(caps)))
    if witness is None:
        return dict(out,status='unresolved',lower=lb)
    ref=y.copy();ref[rows[witness]]=True
    gap_after=weighted_ap(a,ref,w)-weighted_ap(b,ref,w)
    assert orientation*gap_after+5e-14>=float(delta)
    return dict(out,status='exact' if lb==len(witness) else 'bounded',lower=lb,upper=len(witness),
                witness_gap=gap_after,witness_rows=rows[witness].tolist())
