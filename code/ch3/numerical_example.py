"""numerical_example.py - 제3장 제5절 수치 예시: 3단 둥지 {F},{{T,C},B}
기준 경제(가정): 인플레이션 50%에서 법정화폐 70%, USDT 14.2%, USDC 5.8%(두 코인 안 71:29), 일반코인 10%.
이 점유율에서 효용을 거꾸로 구한 뒤 한 가지씩 바꿔 새 균형을 푼다."""
import numpy as np
from scipy.optimize import brentq
RHO, RS, G, ALPHA, DELTA = .75, .25, .45, 5., 40.       # gamma < 2*rho_S 이므로 명제 1에 따라 균형은 하나
S0 = np.array([.70, .142, .058, .10])                   # F, T, C, B
def share(V, rs):
    F, T, C, B = V; IS = rs*np.logaddexp(T/rs, C/rs); IN = RHO*np.logaddexp(IS/RHO, B/RHO); n = 1/(1+np.exp(F-IN)); m = np.exp((IS-IN)/RHO); q = np.exp((T-IS)/rs)
    return np.array([1-n, n*m*q, n*m*(1-q), n*(1-m)])
def solve(V0, rs, g, s):
    for _ in range(100000):
        x = share(V0+np.array([0, g, g, 0])*s, rs)
        if abs(x-s).max() < 1e-13: return x
        s = .5*s+.5*x
    raise RuntimeError
def base(rs, g):
    F, T, C, B = S0; n = 1-F; m = (T+C)/n; IS = RHO*np.log(m/(1-m)); IN = RHO*np.log(np.exp(IS/RHO)+1)
    V = np.array([IN+np.log((1-n)/n), IS+rs*np.log(T/(T+C)), IS+rs*np.log(C/(T+C)), 0.]); return V-np.array([0, g, g, 0])*S0
if __name__ == '__main__':
    V = base(RS, G); st = [np.array(x) for x in ([.97,.01,.01,.01],[.01,.97,.01,.01],[.01,.01,.97,.01],[.01,.01,.01,.97])]
    f = lambda D, rs=RS, g=G, V=V: solve(V+np.array(D, float), rs, g, S0)
    print('기준 재현', f([0,0,0,0]).round(4), '출발점 4곳 최대 차이 %.1e' % max(abs(solve(V, RS, G, s)-S0).max() for s in st))
    print('P1 인플레이션과 스테이블코인 점유율(%)')
    for pi in (0, .25, .5, .75, 1.): s = f([-ALPHA*(pi-.5),0,0,0]); print('  pi=%3.0f%%  스테이블 %.1f  일반코인 %.1f  법정화폐 %.1f' % (pi*100, 100*(s[1]+s[2]), 100*s[3], 100*s[0]))
    adv = V[1]-V[2]; print('P2 네트워크를 뺀 USDT의 효용 우위 %.3f = 디페그 확률 차이 %.2f%%p' % (adv, 100*adv/DELTA))
    for d in (.001, .0025, .005, .0075, .01): s = f([0,-DELTA*d,0,0]); print('  lambda_T +%.2f%%p: 두 코인 안 USDT %.1f%%, 스테이블 합계 %.1f%%' % (100*d, 100*s[1]/(s[1]+s[2]), 100*(s[1]+s[2])))
    V00 = base(RS, 0.); print('  네트워크가 없다면 필요한 우위: %.2f%%p' % (100*(V00[1]-V00[2])/DELTA))
    x = brentq(lambda d: f([0,0,0,-d])[3]-.07, 0, 3); s = f([0,0,0,-x]); print('P3 일반코인 점유율 10%%->7%%: 스테이블 %.1f%% (일반코인 감소분의 %.0f%%), 법정화폐 %.1f%%' % (100*(s[1]+s[2]), 100*(s[1]+s[2]-.2)/.03, 100*s[0]))
    print('P4 USDC 점유율 24.5% 감소 때 빠진 몫의 행선지(%)')
    for lab, rs, g in (('3단(rho_S=0.25)', RS, G), ('3단, 네트워크 없음', RS, 0.), ('2단(rho_S=rho)', RHO, G), ('2단, 네트워크 없음', RHO, 0.)):
        W = base(rs, g); h = lambda d: solve(W+np.array([0,0,-d,0]), rs, g, S0); d = brentq(lambda d: h(d)[2]-.058*.755, 0, 5); e = (h(d)-S0)/(.058*.245)*100; print('  %-18s USDT %.0f  일반코인 %.0f  법정화폐 %.0f' % (lab, e[1], e[3], e[0]))
