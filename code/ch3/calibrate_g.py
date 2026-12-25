"""calibrate_g.py - 제3장 제5절: 네트워크 세기 g의 주별 보정(부분조정 모형)
L_t = log(q/(1-q)),  dL_t = a + b1(2q_{t-1}-1) + b2 L_{t-1} + b3 dlambda_t + b4 log(총유통량)_{t-1} + b5 추세
g = -b1/b2, 조정 속도 xi = -b2.  자료: data/ch4/supply_5coins.csv(DefiLlama, qty = 코인 수량, usd = 달러 가치)"""
import os, sys
import numpy as np, pandas as pd
from math import erfc, sqrt
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', '..', 'data', 'ch4', 'supply_5coins.csv')
Q = pd.read_csv(DATA, header=[0, 1], index_col=0); Q.index = pd.to_datetime(Q.index)
def frame(a, b='2026-12-19', val='usd', freq='W-SUN', drop=()):
    t, c = Q[('USDT', val)], Q[('USDC', val)]
    gap = {k: (1 - Q[(k, 'usd')] / Q[(k, 'qty')]).abs() for k in ('USDT', 'USDC')}            # 하루 가격 이탈 = 디페그 대리변수
    q = (t / (t + c)).loc[a:b].resample(freq).last(); L = np.log(q / (1 - q))
    d = pd.DataFrame(dict(dy=L.diff(), z=(2 * q - 1).shift(1), L=L.shift(1), dlam=(gap['USDT'] - gap['USDC']).loc[a:b].resample(freq).mean() * 100,
                          tot=np.log(t + c).loc[a:b].resample(freq).last().shift(1), tr=np.arange(len(L)) / 52.)).dropna()
    for x, y in drop: d = d[~((d.index >= x) & (d.index <= y))]
    return d
def fit(d, lag=4):
    X = np.c_[np.ones(len(d)), d[['z', 'L', 'dlam', 'tot', 'tr']]]; y = d.dy.values; I = np.linalg.inv(X.T @ X); b = I @ X.T @ y
    u = X * (y - X @ b)[:, None]; S = u.T @ u
    for l in range(1, lag + 1): G = u[l:].T @ u[:-l]; S += (1 - l / (lag + 1)) * (G + G.T)
    t = b[2] / sqrt((I @ S @ I)[2, 2]); return -b[1] / b[2], -b[2], erfc(abs(t) / sqrt(2))
def boot(d, B=5000, block=13, seed=20261225):       # 이동 블록 부트스트랩(13주)
    r = np.random.default_rng(seed); n = len(d); k = int(np.ceil(n / block)); X = np.c_[np.ones(n), d[['z', 'L', 'dlam', 'tot', 'tr']]]; y = d.dy.values; out = []
    for _ in range(B):
        i = (r.integers(0, n - block + 1, k)[:, None] + np.arange(block)).ravel()[:n]; b = np.linalg.lstsq(X[i], y[i], rcond=None)[0]; out.append(-b[1] / b[2])
    return np.percentile(out, [2.5, 97.5])
if __name__ == '__main__':
    SVB, TER = ('2023-03-09', '2023-04-02'), ('2022-05-08', '2022-06-05'); rows = []
    for name, kw in (('기준: 2021-01부터', dict(a='2021-01-01')), ('SVB 제외', dict(a='2021-01-01', drop=[SVB])), ('Terra·SVB 제외', dict(a='2021-01-01', drop=[SVB, TER])),
                     ('2022년 이후', dict(a='2022-01-01')), ('2020-07부터', dict(a='2020-07-01')), ('기준, 코인 수량', dict(a='2021-01-01', val='qty')), ('기준, 수요일 종가', dict(a='2021-01-01', freq='W-WED'))):
        d = frame(**kw); g, xi, p = fit(d); lo, hi = boot(d); rows.append((name, len(d), g, lo, hi, xi, p))
    T = pd.DataFrame(rows, columns=['표본', '주 수', 'g', '95% 하한', '95% 상한', '조정 속도 xi', 'xi의 p(HAC)']); print(T.round(3).to_string(index=False))
    d = frame('2021-01-01'); q = (d.z + 1) / 2; g = rows[0][2]
    print(f'점유율 평균 {q.mean():.3f}, 범위 {q.min():.3f}-{q.max():.3f}, 국소 기울기 2g q(1-q) = {2*g*q.mean()*(1-q.mean()):.3f}, z와 L의 상관 {np.corrcoef(d.z, d.L)[0,1]:.4f}, L의 z에 대한 기울기 {np.polyfit(d.z, d.L, 1)[0]:.2f}')
    for bl in (4, 8, 13, 26): print(f'기준 표본, 블록 {bl}주: 95% 구간', boot(d, block=bl).round(2))
    T.to_csv(os.path.join(HERE, '..', '..', 'results', 'calibration_g.csv'), index=False) if os.path.isdir(os.path.join(HERE, '..', '..', 'results')) else None
