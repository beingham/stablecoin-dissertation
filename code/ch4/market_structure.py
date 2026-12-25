"""market_structure.py - 스테이블코인 16종의 시장구조, 표 4.1의 전체 변화와 재흡수율, 표 4.3, P3(급락 주)를 저장된 자료로 다시 계산한다.
원자료는 code/notebooks/제4장_남은자료_Colab.ipynb로 2026-12-25에 받았다.  실행: python code/ch4/market_structure.py"""
import os, numpy as np, pandas as pd, statsmodels.formula.api as smf
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); END = '2026-12-16'
S = pd.read_csv(f'{P}/data/ch4/stablecoin_supply_16.csv', index_col=0, parse_dates=True)
F = {'CBBTCUSD': pd.to_numeric(pd.read_csv(f'{P}/data/ch5/korea/fred_CBBTCUSD.csv', index_col=0, parse_dates=True).iloc[:, 0], errors='coerce').dropna()}
ROW = []; add = lambda t, p, v: ROW.append(dict(항목=t, 논문=p, 새_값=None if v is None else round(float(v), 4)))
sup = S['2020-07-01':END]; co = [c for c in sup.columns if c != 'TOTAL']; m = sup[co].resample('ME').last(); sh = 100 * m.div(m.sum(axis=1), axis=0); hhi = (sh.fillna(0) ** 2).sum(axis=1)
for d, a, b in (('2020-07', 83.6, 9.0), ('2022-06', 44.4, 36.7), ('2023-12', 71.7, 18.7), ('2026-12', 65.2, 26.3)): add(f'16종 중 USDT {d}(%)', a, sh.USDT[d].iloc[0]); add(f'16종 중 USDC {d}(%)', b, sh.USDC[d].iloc[0])
for d, a in (('2020-07', 7082), ('2022-06', 3476), ('2026-12', 4951)): add(f'HHI {d}', a, hhi[d].iloc[0])
add('달러 연동 전체 2026-12-16(억 달러)', 2805, S.TOTAL['2026-12-16'] / 1e8)
EV = [('2021-10-15', 'USDT', 62.8, None, None), ('2022-05-09', 'UST', -272.3, None, None), ('2022-11-08', None, -41.3, None, None), ('2023-02-13', 'BUSD', -15.3, 79, 78), ('2023-03-10', 'USDC', -26.4, 75, 117), ('2024-01-15', 'TUSD', 12.6, None, None), ('2024-12-30', 'USDT', 45.5, None, None), ('2025-04-02', 'FDUSD', 4.7, None, None)]
D = pd.Timedelta
for d, c, tot, r0, r1 in EV:
    t = pd.Timestamp(d); a, z = t - D(days=1), t + D(days=21); dT = S.TOTAL[z] - S.TOTAL[a]; add(f'표 4.1 {d} 전체 변화(억 달러)', tot, dT / 1e8)
    if r0:
        x = S[c][z] - S[c][a]; o = S.TOTAL - S[c]; pre = o[a] - o[a - D(days=22)]; add(f'표 4.1 {d} 재흡수율(%)', r0, -100 * (dT - x) / x); add(f'표 4.1 {d} 재흡수율, 추세 제거(%)', r1, -100 * (dT - x - pre) / x)
if 'CBBTCUSD' in F:
    btc = F['CBBTCUSD'][:END].asfreq('D').ffill(); lg = np.log(sup[co].where(sup[co] > 5e7)); l = lg.diff().stack().rename('dl').reset_index(); l.columns = ['date', 'coin', 'dl']
    lo, hi = l.dl.quantile([.01, .99]); l['dl'] = l.dl.clip(lo, hi) * 100; l['btc7'] = np.log(btc / btc.shift(7)).reindex(l.date).values * 100; l['own'] = 0; l['other'] = 0
    for d, c, *_ in EV:
        if c is None or d == '2024-12-30': continue        # FTX(시장 충격)와 MiCA(규제)는 코인별 준비금 충격이 아니다
        t = pd.Timestamp(d); w = l.date.between(t, t + D(days=20)); l.loc[w & (l.coin == c), 'own'] = 1; l.loc[w & (l.coin != c), 'other'] = 1
    l = l.dropna()
    for lab, x, v in (('16종', l, (-1.72, .24, .03, .06, .012, 24915)), ('USDT·USDC·DAI', l[l.coin.isin(['USDT', 'USDC', 'DAI'])], (-.84, .23, -.12, .07, .013, 7077))):
        r = smf.ols('dl ~ own + other + btc7 + C(coin)', x).fit(cov_type='cluster', cov_kwds={'groups': x.date.factorize()[0]})
        for n, p, q in (('자기 충격', v[0], r.params.own), ('자기 충격 표준오차', v[1], r.bse.own), ('경쟁 코인 충격', v[2], r.params.other), ('경쟁 코인 충격 표준오차', v[3], r.bse.other), ('BTC 7일', v[4], r.params.btc7), ('N', v[5], r.nobs)): add(f'표 4.3 {lab}: {n}', p, q)
    def coins(t):
        a, b = pd.Timestamp('2020-05-11'), pd.Timestamp('2024-04-20'); return 18_375_000 + (t - a).days * 900 if t < b else 18_375_000 + (b - a).days * 900 + (t - b).days * 450
    w = pd.DataFrame({'s': sup.TOTAL, 'b': btc}).dropna().resample('W-SUN').last(); w['cap'] = [p * coins(t) for t, p in w.b.items()]; w['sh'] = 100 * w.s / (w.s + w.cap); w['r'] = 100 * np.log(w.b).diff(); w['g'] = 100 * np.log(w.s).diff(); w['ds'] = w.sh.diff(); w['dv'] = 100 * w.s.shift() / (w.s.shift() + w.cap) - w.sh.shift(); w['crash'] = (w.r <= -15).astype(int); w = w.dropna(); pass
    H = lambda f: smf.ols(f, w).fit(cov_type='HAC', cov_kwds={'maxlags': 4}); g, c = H('g ~ r'), H('g ~ crash'); k = w[w.crash == 1]
    for n, p, v in (('주 수', 337, len(w)), ('급락 주', 9, len(k)), ('계수', .078, g.params.r), ('p', .009, g.pvalues.r), ('급락 주 증가율', .89, k.g.mean()), ('나머지 주 증가율', .95, w[w.crash == 0].g.mean()), ('차이 p', .95, c.pvalues.crash), ('비중 변화', 2.97, k.ds.mean()), ('가격만의 변화', 2.93, k.dv.mean()), ('비중 처음', 6.4, w.sh.iloc[0]), ('비중 끝', 23.8, w.sh.iloc[-1]), ('비중 최고', 31.7, w.sh.max())): add('P3 ' + n, p, v)
T = pd.DataFrame(ROW); T.to_csv(f'{P}/results/ch4/market_structure.csv', index=False); print(T.to_string(index=False))
