"""Verify exact cost-gap bounds for the exported schedules using only Python integers."""
import csv
from math import isqrt
from fractions import Fraction
from pathlib import Path

D = 10**12
M = 100000
def icbrt(x):
    y = 1 << ((x.bit_length()+2)//3)
    while True:
        z = (2*y + x//(y*y))//3
        if z >= y:
            assert y**3<=x<(y+1)**3
            return y
        y = z

def lower_bound(model):
    # At x=(2i+1)/(2M), E + 4*x**2 = b/M**2.
    e = {'lq':3040873194, 'power':798573717}[model]
    tot = 0
    for i in range(M):
        b = e+(2*i+1)**2
        if model=='power':
            tot += icbrt(27*b*D**3//(4*M*M))
        else:
            tot += isqrt(4*b*D**2//(M*M))
    return Fraction(tot,M*D)-Fraction(e,M*M)-Fraction(32,24*M*M)

def upper_bound(x,model):
    n = len(x)-1
    assert x[0]==D and x[-1]==0 and n==32
    total = 0
    for a,b in zip(x,x[1:]):
        v = (a-b)*n
        assert v>=0
        slippage = v*v if model=='lq' else v*(isqrt(v*D)+1)
        total += 3*slippage+4*(a*a+a*b+b*b)
    return Fraction(total,3*n*D**2)

def ceil_scaled(x,scale):
    return -((-x*scale)//1)

if __name__=='__main__':
    folder = Path('results')
    bounds = {m: lower_bound(m) for m in ['lq','power']}
    with (folder/'schedules.csv').open() as f,(folder/'bounds.csv').open('w',newline='') as out:
        wr = csv.writer(out)
        wr.writerow(['model','seed','lower_times_1e12_floor','upper_times_1e12_ceil',
                     'gap_times_1e9_ceil','relative_gap_times_1e8_ceil'])
        for row in list(csv.reader(f))[1:]:
            m,seed,*x = row
            lo = bounds[m]
            hi = upper_bound(list(map(int,x)),m)
            assert hi>=lo>0
            res = [m,seed,int(lo*D),ceil_scaled(hi,D),ceil_scaled(hi-lo,10**9),
                   ceil_scaled((hi-lo)/lo,10**8)]
            wr.writerow(res)
            print(*res)
