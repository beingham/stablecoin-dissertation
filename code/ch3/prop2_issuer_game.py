"""prop2_issuer_game.py - 제3장 제3절: 양면 플랫폼 2단계 균형, 명제 2(준비금 선택 조건), 따름정리 (iii)의 수치 예시
경로 T(USDT), C(USDC), F(법정화폐).  s_j ~ exp(a_j + gp[y_j + k(1-y_j)]),  y_j ~ exp(b_j + gr[s_j + k(1-s_j)])
k는 상호운용성(Cremer, Rey, Tirole 2000의 연결 품질). 코드의 K = (1-k)I + k11'는 이 식을 행렬로 쓴 것이다.
a_j = abar_j - f_j - dp*lam_j,  b_j = bbar_j - dr*lam_j,  이윤 = s_j (f_j + r(lam_j)),  r(lam) = R*(1 - exp(-lam/L))"""
import numpy as np
from scipy.optimize import minimize
sm = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
def stage2(a, b, gp, gr, k):
    K = (1 - k) * np.eye(3) + k; s = y = np.ones(3) / 3
    for _ in range(50000):
        s2 = sm(a + gp * K @ y); y2 = sm(b + gr * K.T @ s2); e = abs(s2 - s).max() + abs(y2 - y).max(); s, y = s2, y2
        if e < 1e-15: break
    return s, y, K
def omega(a, b, gp, gr, k):                       # 되먹임을 포함한 미분
    s, y, K = stage2(a, b, gp, gr, k); Js, Jy = np.diag(s) - np.outer(s, s), np.diag(y) - np.outer(y, y)
    A = np.linalg.inv(np.eye(3) - gp * gr * Js @ K @ Jy @ K.T); return np.diag(A @ (gp * Js @ K @ Jy)) / np.diag(A @ Js), s
R, Lr = .6, .15; r = lambda x: R * (1 - np.exp(-x / Lr)); dr_ = lambda x: R / Lr * np.exp(-x / Lr)
def nash(abar, bbar, gp, gr, k, dp, dr):
    x = np.array([[1., .1], [1., .1]])            # 행: 발행사 T, C / 열: 수수료 f, 준비금 위험 lam
    def ab(x): f, l = np.r_[x[:, 0], 0], np.r_[x[:, 1], 0]; return abar - f - dp * l, bbar - dr * l
    for _ in range(300):
        old = x.copy()
        for j in (0, 1):
            def loss(v): z = x.copy(); z[j] = v; s = stage2(*ab(z), gp, gr, k)[0]; return -s[j] * (v[0] + r(v[1]))
            x[j] = minimize(loss, x[j], method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-15, maxiter=4000)).x
        if abs(x - old).max() < 1e-8: break
    return x, *omega(*ab(x), gp, gr, k)
if __name__ == '__main__':
    abar, bbar, dp, dr = np.array([.5, 0, 0.]), np.array([.5, 0, 0.]), 1., .8
    print('명제 2 확인: 내시 균형을 수치로 풀어 r\'(lam)과 dp + dr*omega를 비교')
    for k in (0, .6, 1.):
        x, w, s = nash(abar, bbar, 1.6, 1.8, k, dp, dr)
        for j, n in enumerate(('USDT', 'USDC')): print(f'  kappa={k:.1f} {n}: 점유율 {s[j]:.3f}, omega {w[j]:.3f}, lam {x[j,1]:.4f}, r\'(lam) {dr_(x[j,1]):.4f}, dp+dr*omega {dp+dr*w[j]:.4f}')
    print('omega의 비교정태(고유 효용 고정: a=b=(0.5,0,0))'); a = np.array([.5, 0, 0.])
    for gp, gr in ((.4, .45), (.8, .9), (1.2, 1.35), (1.6, 1.8)): print('  gp,gr', gp, gr, 'omega', omega(a, a, gp, gr, 0)[0][:2].round(3))
    for k in (0, .3, .6, .9, 1): print('  kappa', k, 'omega', omega(a, a, 1.6, 1.8, k)[0][:2].round(3))
    g = np.random.default_rng(1)
    for lab, same in (('두 측의 고유 효용이 같을 때', True), ('두 측의 고유 효용이 다를 때', False)):
        n = 4000; c = np.zeros(4)
        for _ in range(n):
            a = g.normal(0, .6, 3); b = a if same else g.normal(0, .6, 3); gp, gr = g.uniform(.1, 1.9, 2); k = g.uniform(0, .9)
            w, s = omega(a, b, gp, gr, k); y = stage2(a, b, gp, gr, k)[1]
            c += [omega(a, b, gp, gr, min(k + .05, 1))[0][0] > w[0] + 1e-9, omega(a, b, gp * 1.03, gr * 1.03, k)[0][0] < w[0] - 1e-9, (w[0] - w[1]) * (s[0] - s[1]) < 0, (w[0] - w[1]) * (y[0] - y[1]) < 0]
        print(f'  {lab}(무작위 {n}개) 예외 비율: kappa 증가 {c[0]/n:.2%}, 네트워크 증가 {c[1]/n:.2%}, 보유자 점유율 순위 {c[2]/n:.1%}, 가맹·거래소 점유율 순위 {c[3]/n:.1%}')
    # 보조정리 1: gp*gr*(1-k)^2 < 4이면 2단계 균형은 하나
    def fix(a, b, gp, gr, k, s):
        for _ in range(200000):
            n = sm(a + gp * (1 - k) * sm(b + gr * (1 - k) * s)); e = abs(n - s).max(); s = n
            if e < 1e-14: break
        return s
    h = np.random.default_rng(7); ST = .97 * np.eye(3) + .01
    def multi(lo, hi, n, sym):
        c = 0
        for _ in range(n):
            k = h.uniform(0, .9); P = h.uniform(lo, hi); gp = np.sqrt(P) * np.exp(h.normal(0, .5)) / (1 - k); gr = P / gp / (1 - k) ** 2
            a, b = (np.array([0, 0, -20.]),) * 2 if sym else (h.normal(0, .6, 3), h.normal(0, .6, 3))
            S = [fix(a, b, gp, gr, k, x) for x in ST]; c += max(abs(S[0] - S[i]).max() for i in (1, 2)) > 1e-5
        return c
    print('보조정리 1 확인(출발점 3곳에서 다른 균형으로 간 경우의 수)')
    print('  조건 안(곱 0.05-3.95), 무작위:', multi(.05, 3.95, 3000, False), '/ 3000')
    print('  조건 밖(곱 4.2-8), 두 경로 대칭:', multi(4.2, 8, 300, True), '/ 300')
