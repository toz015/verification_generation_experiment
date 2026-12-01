# Exhaustive check that conformal selection + BH controls FDR conditionally on the pooled multiset of (score, label)
# (the property Theorem 1 needs when the cutoff depends on calibration and test tasks). Usage: python conditional_fdr_check.py ALPHA
# Is conformal-selection BH FDR controlled CONDITIONAL on the pooled multiset of (score,label)?
# Pool of N=n+m items with distinct scores (rank 0 = highest) and labels; uniformly random n-subset is calibration.
import itertools, sys
from fractions import Fraction
def bh(p, a):
    m=len(p); s=sorted(p); k=0
    for r in range(1,m+1):
        if s[r-1] <= a*r/m: k=r
    return k
def F(labels, n, a):
    N=len(labels); m=N-n; tot=Fraction(0); cnt=0
    for C in itertools.combinations(range(N), n):
        Cs=set(C); T=[i for i in range(N) if i not in Cs]
        # p_j = (1+#{i in C: Y_i=0, rank_i < rank_j})/(n+1)
        p=[(1+sum(1 for i in C if labels[i]==0 and i<j))/(n+1) for j in T]
        k=bh(p,a)
        if k>0:
            thr=a*k/m
            R=[T[t] for t in range(m) if p[t]<=thr]
            # BH rejects all with p<=a*k/m
            fd=sum(1 for j in R if labels[j]==0)
            tot+=Fraction(fd, len(R))
        cnt+=1
    return tot/cnt
a=float(sys.argv[1]) if len(sys.argv)>1 else 0.2
worst=[]
for n in range(1,8):
    for m in range(2,6):
        N=n+m
        if N>11: continue
        best=(0,None)
        for lab in itertools.product([0,1], repeat=N):
            f=F(lab,n,a)
            if f>best[0]: best=(f,lab)
        worst.append((n,m,float(best[0]),best[1]))
        print(n,m,round(float(best[0]),4), best[1], flush=True)
