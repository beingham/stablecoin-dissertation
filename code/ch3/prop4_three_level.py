
"""prop4_three_level.py - 3단 둥지 {F},{{T,C},B}: 명제 1(일반화), 명제 4, P2 따름정리, 둥지 모수 보정"""
import numpy as np
from scipy.optimize import brentq
rng=np.random.default_rng(20261225)
def share(V,r,rs):                       # V=(F,T,C,B); r=크립토 둥지, rs=스테이블코인 하위 둥지
    F,T,C,B=V; a=np.array([T,C])/rs; k=a.real.max(); IS=k+np.log(np.exp(a-k).sum()); q=np.exp(a-IS)
    w=np.array([rs*IS,B])/r; k=w.real.max(); IN=k+np.log(np.exp(w-k).sum()); m=np.exp(w[0]-IN)
    n=1/(1+np.exp(F-r*IN)); return np.array([1-n,n*m*q[0],n*m*q[1],n*(1-m)]),q,m,n
def jac(V,r,rs,h=1e-30):                  # 복소 미분(반올림 오차 없음)
    return np.array([share(V+1j*h*e,r,rs)[0].imag/h for e in np.eye(4)]).T
def solve(V0,g,r,rs,s0,it=20000):
    s=np.array(s0,float)
    for _ in range(it):
        x=share(V0+g*s,r,rs)[0]
        if abs(x-s).max()<1e-12: return x
        s=.5*s+.5*x
    return s
def prop1(N=20000):
    worst=0
    for _ in range(N):
        r=rng.uniform(.15,1); rs=r*rng.uniform(.1,1); V=rng.normal(0,1.5,4)*rng.choice([.2,1,3])
        worst=max(worst,abs(jac(V,r,rs)).sum(1).max()*2*rs)
    print('명제 1: 행 절댓값 합 x 2*rho_S 의 최댓값 =',round(worst,4),'(<=1이어야 함)')
    bad=0
    for _ in range(300):
        r=rng.uniform(.3,1); rs=r*rng.uniform(.2,1); g=rng.uniform(0,1.9*rs,4); V=rng.normal(0,1,4)
        S=[solve(V,g,r,rs,x) for x in ([.97,.01,.01,.01],[.01,.97,.01,.01],[.01,.01,.97,.01],[.01,.01,.01,.97])]
        bad+=max(abs(S[0]-x).max() for x in S)>1e-7
    print('   gamma<2rho_S 무작위 300개에서 균형이 둘 이상인 경우:',bad)
def D_formula(q_T,m,n,r,rs):
    z=rs*((1-m)/r+(1-n)*m); return q_T*(1-z)/(q_T+(1-q_T)*z)
def prop4(N=20000):
    e1=0; wrong=0; eq2=0
    for _ in range(N):
        r=rng.uniform(.2,1); rs=r*rng.uniform(.1,.98); V=rng.normal(0,1,4)
        s,q,m,n=share(V,r,rs); ds=-jac(V,r,rs)[:,2]
        e1=max(e1,abs(-ds[1]/ds[2]-D_formula(q[0],m,n,r,rs)))
        wrong+=not (ds[1]/s[1]>ds[3]/s[3])
        s2,*_=share(V,r,r); d2=-jac(V,r,r)[:,2]; eq2=max(eq2,abs(d2[1]/s2[1]-d2[3]/s2[3]))
    print('명제 4: 전환율 공식 최대오차 %.1e, T의 증가율<=B인 경우 %d건, 2단(rho_S=rho)에서 T와 B 증가율 차이 최대 %.1e'%(e1,wrong,eq2))
def leader(N=2000):
    bad=0;flip=0
    for _ in range(N):
        r=rng.uniform(.3,1); rs=r*rng.uniform(.2,1); g=rng.uniform(0,1.9)*rs; V=rng.normal(0,1,4); D=-rng.uniform(.001,1); V[1]=V[2]+D
        gg=np.array([0,g,g,0])
        for s0 in ([.01,.97,.01,.01],[.01,.01,.97,.01]):
            s=solve(V,gg,r,rs,s0); bad+=s[1]>s[2]+1e-9
    # 조건 밖: gamma*(s_T+s_C)/rho_S>2 이면 열세인 T도 지배 가능
    V=np.array([0,.0,.02,-3.]); s=solve(V,np.array([0,1.2,1.2,0]),.5,.2,[.01,.97,.01,.01])
    print('P2 따름정리: 조건 안에서 열세 코인이 지배한 경우 %d건; 조건 밖 예 s_T=%.3f, s_C=%.3f, gamma(s_T+s_C)/rho_S=%.2f'%(bad,s[1],s[2],1.2*(s[1]+s[2])/.2))
# 억 달러. 전체 유통량 1,350/1,370은 근삿값(민감도는 sens). 증감은 표의 관측값
EVENTS={'SVB(USDC 충격)':dict(C=432.0,dC=-105.7,dO=79.3,O=1350.0-432.0),'BUSD(발행 중단)':dict(C=161.5,dC=-74.6,dO=59.3,O=1370.0-161.5)}
def finite(ev,r,mc,n,rs,mult=0.):
    """충격 전 점유율에서 효용을 역산하고, 충격 코인의 감소율을 맞춘 뒤 나머지의 증가를 계산. mult=gamma*(s_T+s_C)/rho_S"""
    S=ev['C']+ev['O']; m=S/(S+mc); qC=ev['C']/S; qT=1-qC
    VS=r*np.log(m/(1-m)); VT=VS+rs*np.log(qT); VC=VS+rs*np.log(qC); IN=r*np.log(np.exp(VS/r)+1); VF=IN+np.log((1-n)/n)
    V=np.array([VF,VT,VC,0.]); s0=share(V,r,rs)[0]; g=mult*rs/(s0[1]+s0[2]); G=np.array([0,g,g,0]); V0=V-G*s0
    tC=s0[2]*(1+ev['dC']/ev['C'])          # 충격 뒤 충격 코인의 점유율(관측)
    def resid(tT):                         # 충격 뒤 T의 점유율 tT를 두면 V_T, V_C가 정해진다
        VT2=V0[1]+g*tT; VC2=VT2-rs*np.log(tT/tC); return share(np.array([V0[0],VT2,VC2,V0[3]]),r,rs)[0],tT
    f=lambda tT: resid(tT)[0][1]-tT
    grid=np.linspace(s0[1],s0[1]+(s0[2]-tC),400); v=[f(x) for x in grid]
    k=next(i for i in range(1,400) if v[i-1]*v[i]<=0)      # 원래 균형에서 이어지는 첫 해
    d=resid(brentq(f,grid[k-1],grid[k]))[0]-s0
    return d/-d[2]
def calib():
    for nm,ev in EVENTS.items():
        D=ev['dO']/-ev['dC']; mcB=ev['BTC']
        print(nm,'관측 전환율 %.3f'%D)
        for r in (.5,.75,1.):
            for lab,mc in (('BTC만',mcB),('전체 암호자산(BTC 비중 42%)',mcB/.42)):
                for n in (.01,.3):
                    row=[]
                    for mult in (0.,1.):
                        try: rs=brentq(lambda y: finite(ev,r,mc,n,y,mult=mult)[1]-D,.01*r,r)
                        except (ValueError,StopIteration): rs=np.nan
                        row.append(rs)
                    two=finite(ev,r,mc,n,r)
                    print('  rho=%.2f %-22s n=%.2f | rho_S=%.3f (네트워크 1.0일 때 %.3f) | 2단 예측: 다른 스테이블 %.3f, 일반코인 %.3f, 법정화폐 %.3f'%(r,lab,n,row[0],row[1],two[1],two[3],two[0]))

def crit():
    print('2단 구조(rho_S=rho)로 관측 전환율이 나오는 네트워크 세기 gamma(s_T+s_C)/rho_S')
    for nm,ev in EVENTS.items():
        D=ev['dO']/-ev['dC']
        for r in (.5,.75,1.):
            f=lambda k: finite(ev,r,ev['BTC'],.1,r,mult=k)[1]-D
            g=np.linspace(0,1.98,100); v=[]
            for k in g:
                try: v.append(f(k))
                except (ValueError,StopIteration): v.append(np.nan)
            i=[j for j in range(1,len(g)) if v[j-1]<0<=v[j]]
            print('  %s rho=%.2f: %s'%(nm,r,'%.2f'%g[i[0]] if i else '1.98 이하에 없음; 마지막 값 %.2f'%(np.nanmax(v)+D)))
def sens():
    print('전체 유통량 가정 민감도(rho=0.75, BTC만, n=0.1, 네트워크 0)')
    for nm,ev in EVENTS.items():
        D=ev['dO']/-ev['dC']
        print('  ',nm,[(T,round(brentq(lambda y: finite({**ev,'O':T-ev['C']},.75,ev['BTC'],.1,y)[1]-D,.01,.75),3)) for T in (1250,1350,1450)])

if __name__=='__main__':
    EVENTS['SVB(USDC 충격)']['BTC']=3931.0  # 억 달러
    EVENTS['BUSD(발행 중단)']['BTC']=4201.0
    prop1(); prop4(); leader(); calib(); crit(); sens()
