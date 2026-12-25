"""daily_regressions.py - 제4장의 일별 자료 회귀 두 건(2020-07–2025-04).
(가) 제5절 3: log(USDT/USDC 유통량)의 변화를 가격 이탈 차이(준비금 항)와 전날 점유율 차이(네트워크 항)에 회귀
(나) 제5절 6: 코인별 유통량 변화를 자기 코인의 가격 이탈에 회귀하고, 두 코인의 계수 차이를 검정
이탈 = |1 - 종가| (%), 유통량은 달러 가치.  실행: python code/ch4/daily_regressions.py"""
import os, numpy as np, pandas as pd, statsmodels.formula.api as smf
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
m = pd.read_csv(f'{H}/base/master_daily.csv', index_col=0, parse_dates=True)
s = pd.read_csv(f'{H}/ch4/supply_5coins.csv', header=[0, 1], index_col=0); s.index = pd.to_datetime(s.index); s = pd.DataFrame({c: s[c].usd for c in ('USDT', 'USDC')})
d = pd.DataFrame({'dT': 100 * m.p_usdt.sub(1).abs(), 'dC': 100 * m.p_usdc.sub(1).abs(), 'btc': 100 * m.r_btc}).join(np.log(s) * 100); d['r'] = d.USDT - d.USDC; q = s.USDT / s.sum(axis=1)
d['net'] = (2 * q - 1).shift(1).reindex(d.index); d['gap'] = d.dC - d.dT
SVB = (d.index >= '2023-03-01') & (d.index <= '2023-03-31'); hac = lambda f, x, L: smf.ols(f, x).fit(cov_type='HAC', cov_kwds={'maxlags': L})
print('(가) 준비금 항 = USDC 이탈 - USDT 이탈(%), 네트워크 항 = 전날 2q-1')
for h in (1, 7):
    d['y'] = d.r.shift(-(h - 1)) - d.r.shift(1)
    for lab, x in (('전체', d), ('2023년 3월 제외', d[~SVB])):
        x = x.dropna(subset=['y', 'gap', 'net']); r = hac('y ~ gap + net', x, 7 if h == 1 else 14); print(f"  {h}일 변화, {lab}: 준비금 {r.params['gap']:+.2f} (p = {r.pvalues['gap']:.3f}), 네트워크 {r.params['net']:+.2f} (p = {r.pvalues['net']:.3f}), N {int(r.nobs)}, R2 {r.rsquared:.3f}")
print('(나) 자기 코인 이탈 1%p당 유통량 변화(%), 날짜로 군집')
for h in (1, 7):
    for lab, k in (('전체', slice(None)), ('2023년 3월 제외', ~SVB)):
        x = pd.concat([pd.DataFrame({'date': d.index, 'T': t, 'dev': d[c], 'btc': d.btc, 'y': d[n].shift(-(h - 1)) - d[n].shift(1)})[k] for n, c, t in (('USDT', 'dT', 1), ('USDC', 'dC', 0))]).dropna()
        r = smf.ols('y ~ dev + T + dev:T + btc + btc:T', x).fit(cov_type='cluster', cov_kwds={'groups': x.date.factorize()[0]}); f = r.t_test('dev + dev:T = 0')
        print(f"  {h}일 변화, {lab}: USDT {f.effect[0]:+.2f} (p = {float(f.pvalue):.3f}), USDC {r.params['dev']:+.2f} (p = {r.pvalues['dev']:.3f}), 차이 p = {r.pvalues['dev:T']:.3f}, N {len(x)}")
