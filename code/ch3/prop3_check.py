"""prop3_check.py - 제3장 제6절: 명제 3의 식을 수치 미분으로 확인하고 예시 기울기를 계산
V_F = -pi, V_D = vD - cD, V_S = vS, 달러 둥지 {D, S}의 모수 rho_D"""
import numpy as np
def parts(pi, cD, vD, vS, r):
    d = np.array([vD - cD, vS]) / r; k = d.real.max(); I = k + np.log(np.exp(d - k).sum()); A = np.exp(d[1] - I); return A, 1 / (1 + np.exp(-pi - r * I))
s = lambda *a: np.prod(parts(*a))
def slope(*a): A, n = parts(*a); return A * n * (1 - n)
def cross(pi, cD, vD, vS, r):                       # 1 - A는 자릿수 손실이 없게 따로 계산
    A, n = parts(pi, cD, vD, vS, r); return A * n * (1 - n) / (1 + np.exp((vS - vD + cD) / r)) * (1 / r - (1 - 2 * n))
if __name__ == '__main__':
    g = np.random.default_rng(20261225); e1 = e2 = 0; neg = 0; h = 1e-30
    for _ in range(20000):
        pi, cD, vD, vS, r = g.uniform(0, 2), g.uniform(0, 4), g.normal(), g.normal(), g.uniform(.1, 1)
        e1 = max(e1, abs(s(pi + 1j * h, cD, vD, vS, r).imag / h / slope(pi, cD, vD, vS, r) - 1))
        c = slope(pi, cD + 1j * h, vD, vS, r).imag / h; x = cross(pi, cD, vD, vS, r); neg += x <= 0
        e2 = max(e2, abs(c - x))
    print(f'무작위 2만 개: ds/dpi 최대 상대오차 {e1:.1e}, 교차미분 최대 절대오차 {e2:.1e}, 교차미분이 양이 아닌 경우 {neg}')
    print('예시(vD = 0, vS = -1, rho_D = 0.5, pi = 0.5)')
    for cD in (0, 1, 2, 4): A, n = parts(.5, cD, 0, -1, .5); print(f'  cD = {cD}: ds/dpi = {slope(.5, cD, 0, -1, .5):.3f}, 둥지 안 S 비중 A = {A:.3f}, 스테이블코인 점유율 {A*n:.3f}')
