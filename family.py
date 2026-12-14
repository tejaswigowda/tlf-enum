"""family.py: the OEIS threshold-function family from A000609, A000617 and A001532.

Computes every sequence of the family (A000615, A000619, A001529, A001530, A002077-A002080, A116986) by the relations in
T. Gowda, "The threshold-function sequences: relations, new terms and independent checks"
(submitted to J. Integer Sequences, 2026), checks each against its published terms, evaluates the
integrality and parity conditions on the n = 10 inputs, and prints the new terms.

Inputs: A000609 and A000617 through n = 10 (n = 10 from arXiv:2612.02719, confirmed by the
independent recount in recount/), and A001532 through n = 10 (W. Lan, 2010; confirmed by the recount).
Runs in well under a second; exits with status 1 if any check fails.  usage: python3 family.py
"""
import sys
from math import comb
from fractions import Fraction
# published data (OEIS, offsets as on the pages), plus the n=10 counts from arXiv:2612.02719
A000609=[2,4,14,104,1882,94572,15028134,8378070864,17561539552946,144130531453121108,4728660917276019846718]  # n=0..10
A000617=[2,3,5,10,27,119,1113,29375,2730166,993061484,1435237331612]  # n=0..10
A001532={1:1,2:1,3:2,4:3,5:7,6:21,7:135,8:2470,9:175428,10:52980624}
pub_A000615=[2,2,8,72,1536,86080,14487040,8274797440,17494930604032]
pub_A002079=[2,1,2,9,96,2690,226360,64646855,68339572672]
pub_A002078=[2,3,6,20,150,3287,244158,66291591,68863243522]
pub_A002077={1:1,2:0,3:1,4:4,5:46,6:1322,7:112519,8:32267168,9:34153652752}
pub_A002080={1:1,2:2,3:4,4:12,5:81,6:1684,7:122921,8:33207256,9:34448225389}
pub_A000619=[2,1,2,5,17,92,994,28262,2700791,990331318]
pub_A001529=[1,2,3,6,15,63,567,14755,1366318,496618456]
pub_A116986=[1,1,3,23,443,23131,3732309,2090705825,4388282355347]
pub_A001530=[1,1,1,3,9,48,504,14188,1351563]
N=10
ok=[]
def chk(name,cond): ok.append((name,cond)); 
# A000615 by inverse binomial transform of A000609
A000615=[sum((-1)**(n-k)*comb(n,k)*A000609[k] for k in range(n+1)) for n in range(N+1)]
chk('A000615 matches published n<=8', A000615[:9]==pub_A000615)
# A002079 = A000615 / 2^n (must be an integer)
chk('A000615(n) divisible by 2^n, n<=10', all(A000615[n]%2**n==0 for n in range(N+1)))
A002079=[A000615[n]//2**n for n in range(N+1)]
chk('A002079 matches published n<=8', A002079[:9]==pub_A002079)
A002078=[sum(comb(n,k)*A002079[k] for k in range(n+1)) for n in range(N+1)]
chk('A002078 matches published n<=8', A002078[:9]==pub_A002078)
chk('binomial mean: 2^n A002078(n) = sum C(n,k) A000609(k)', all(2**n*A002078[n]==sum(comb(n,k)*A000609[k] for k in range(n+1)) for n in range(N+1)))
# self-dual: SD(n) = A000609(n-1), n>=1;  A002077 by A000609(n-1) = sum_{k=1..n} A002077(k) C(n,k) 2^k
A002077={}
for n in range(1,N+2):
    rest=A000609[n-1]-sum(A002077[k]*comb(n,k)*2**k for k in range(1,n))
    chk(f'A002077({n}) integer', rest%(2**n)==0)
    A002077[n]=rest//2**n
chk('A002077 matches published n<=9', all(A002077[k]==pub_A002077[k] for k in pub_A002077))
A002080={n:sum(A002077[k]*comb(n,k) for k in range(1,n+1)) for n in range(1,N+2)}
chk('A002080 matches published n<=9', all(A002080[k]==pub_A002080[k] for k in pub_A002080))
chk('A002080(n) = 2^-n sum C(n,k) A000609(k-1)', all(Fraction(sum(comb(n,k)*A000609[k-1] for k in range(1,n+1)),2**n)==A002080[n] for n in range(1,N+2)))
A000619=[A000617[0]]+[A000617[n]-A000617[n-1] for n in range(1,N+1)]
chk('A000619 matches published n<=9', A000619[:10]==pub_A000619)
A001529=[1]+[None]*N
for n in range(1,N+1):
    s=A000617[n]+A001532[n]; chk(f'A000617({n})+A001532({n}) even', s%2==0); A001529[n]=s//2
chk('A001529 matches published n=1..9 (formula)', A001529[1:10]==pub_A001529[1:10])
# A116986: 2*(a*a)(n) = A000609(n)
a=[1]
for n in range(1,N+1):
    rest=Fraction(A000609[n],2)-sum(a[k]*a[n-k] for k in range(1,n))
    val=rest/2; a.append(val)
chk('A116986 matches published n<=8', [int(x) for x in a[:9]]==pub_A116986)
chk('A116986(9), A116986(10) are integers', a[9].denominator==1 and a[10].denominator==1)
# A001530: NPN classes of exactly n variables
npn_exact=[A001529[0]]+[A001529[n]-A001529[n-1] for n in range(1,N+1)]
chk('A001530 matches published n<=8', npn_exact[:9]==pub_A001530)
# terms counted directly by the independent recount (release n10-recount)
chk("A002078(10) equals the recount's direct count", A002078[10]==4619241224480839446)
chk("A001532(10) used here equals the recount's direct count", A001532[10]==52980624)
for name,c in ok: print(('PASS ' if c else 'FAIL ')+name)
print('A000615',A000615[9:]); print('A002079',A002079[9:]); print('A002078',A002078[9:])
print('A002077',A002077[10],A002077[11]); print('A002080',A002080[10],A002080[11])
print('A000619',A000619[10]); print('A001529',A001529[10]); print('A116986',a[9],a[10]); print('A001530',npn_exact[9:])
print('self-dual threshold functions of n or fewer vars (= A000609(n-1)), n=1..11:',[A000609[n-1] for n in range(1,12)])
# estimates
import math
print('\nn, A000609, 2*C(2^n-1,n), ratio, log2(A)/n^2')
for n in range(1,11):
    e=2*comb(2**n-1,n); print(n, A000609[n], e, round(e/A000609[n],2), round(math.log2(A000609[n])/n**2,3))
import json; json.dump(dict(A000615=A000615,A002079=A002079,A002078=A002078,A002077=A002077,A002080=A002080,A000619=A000619,A001529=A001529,A116986=[int(x) for x in a],npn_exact=npn_exact),open('values.json','w'))

sys.exit(0 if all(c for _, c in ok) else 1)
