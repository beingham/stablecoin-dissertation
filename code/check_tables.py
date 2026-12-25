"""check_tables.py - 묶음의 자료만으로 논문 표의 숫자를 다시 계산한다.
표 4.1(5개 코인), 4.2, 5.1(통제 개월), 5.4, 5.5, 5.6, 5.10과 제4·5장 본문의 일부 숫자.  실행: python code/check_tables.py"""
import os, numpy as np, pandas as pd
from scipy import stats
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); T = pd.Timestamp; pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
S = pd.read_csv(f'{H}/data/ch4/supply_5coins.csv', header=[0, 1], index_col=0); S.index = pd.to_datetime(S.index); U = pd.DataFrame({k: S[k].usd / 1e8 for k in S.columns.get_level_values(0).unique()})
rows = []
for ev, own, day in (('CFTC', 'USDT', '2021-10-15'), ('Terra', None, '2022-05-09'), ('FTX', None, '2022-11-08'), ('BUSD', 'BUSD', '2023-02-13'), ('SVB', 'USDC', '2023-03-10'), ('TUSD', 'TUSD', '2024-01-15'), ('MiCA', 'USDT', '2024-12-30'), ('FDUSD', 'FDUSD', '2025-04-02')):
    a, z = T(day) - pd.Timedelta(days=1), T(day) + pd.Timedelta(days=21); d = U.loc[z] - U.loc[a]
    rows.append({'사건': ev, '충격 코인': own or '-', '변화(억 달러)': d[own] if own else np.nan, '변화(%)': 100 * d[own] / U.loc[a, own] if own else np.nan, 'USDT': d.USDT, 'USDC': d.USDC})
print('표 4.1 (사건 전날부터 21일 뒤, 달러 가치)'); print(pd.DataFrame(rows).round(1).to_string(index=False))
q = 100 * U.USDT / (U.USDT + U.USDC); L = 100 * np.log(U.USDT / U.USDC); print('\n표 4.2')
for ev, a, b, c in (('SVB', '2023-03-09', '2023-03-13', '2023-03-31'), ('Terra', '2022-05-09', '2022-05-13', '2022-05-31')): print(f'  {ev}: 전체 {L[c]-L[a]:+.1f}, 급성 {L[b]-L[a]:+.1f}, 회복 뒤 {L[c]-L[b]:+.1f}, USDT 점유율 {q[a]:.1f} → {q[b]:.1f} → {q[c]:.1f}')
D = pd.read_csv(f'{H}/data/ch5/daily_premium.csv', parse_dates=['date']); m = D.set_index('date').groupby('currency').premium_pct.resample('ME').mean().dropna().reset_index(); m = m[m.date <= '2026-11-30']
print('\n표 5.4'); print(m.groupby('currency').agg(시작=('date', 'min'), 끝=('date', 'max'), 월수=('date', 'size'), 평균=('premium_pct', 'mean'), 최대=('premium_pct', 'max')).loc[['TRY', 'ZAR', 'BRL', 'PLN', 'MXN', 'IDR']].to_string(float_format='%.2f'))
P = pd.read_csv(f'{H}/data/ch5/panel_monthly.csv', parse_dates=['date']).dropna(subset=['infl']); print('\n표 5.1(통제 개월), 5.5'); print(P.groupby('currency').agg(국가월=('infl', 'size'), 물가=('infl', 'mean'), 프리미엄=('premium_pct', 'mean'), 통제개월=('cc', 'sum')).round(1).to_string(), '\n합계', len(P))
def fe(d, y='premium_pct', X=('infl',)):
    d = d.dropna(subset=[y, *X]); w = lambda s: s - s.groupby(d.currency).transform('mean'); A = np.column_stack([w(d[c]) for c in X]); v = w(d[y]).values
    B = np.linalg.inv(A.T @ A); b = B @ A.T @ v; s = pd.DataFrame(A * (v - A @ b)[:, None]).groupby(d.date.values).sum().values; G = len(s); n = len(d); k = A.shape[1] + d.currency.nunique()
    V = B @ (s.T @ s) @ B * G / (G - 1) * (n - 1) / (n - k); return b, 2 * stats.t.sf(abs(b / np.sqrt(np.diag(V))), G - 1), n
P['x'] = P.infl * P.cc; P['alt'] = P.premium_vs_blue_pct.where(P.currency == 'ARS', P.premium_pct); print('\n표 5.6(통화 고정효과, 날짜 군집 p)')
for lab, d, y, X in (('전체', P, 'premium_pct', ['infl']), ('튀르키예 제외', P[P.currency != 'TRY'], 'premium_pct', ['infl']), ('아르헨티나 제외', P[P.currency != 'ARS'], 'premium_pct', ['infl']), ('자본통제 기간 제외', P[P.cc == 0], 'premium_pct', ['infl']),
                     ('상호작용(물가, 물가×통제, 통제)', P, 'premium_pct', ['infl', 'x', 'cc']), ('아르헨티나 병행환율 대비', P, 'alt', ['infl']), ('BTC 프리미엄 통제', P, 'premium_pct', ['infl', 'btc_premium_pct'])):
    b, p, n = fe(d, y, X); print(f'  {lab}: 계수', b.round(3), 'p', p.round(4), 'N', n)
print('\n표 5.10')
for lab, f in (('아르헨티나 blue', 'ARS'), ('나이지리아 2021년 보도 환율(2022–2023년은 ch5/nigeria_parallel.py)', 'NGN'), ('우크라이나 PrivatBank', 'UAH')):
    x = pd.read_csv(f'{H}/data/ch5/parallel_{f}.csv', index_col=0); r = 100 * (x.close / x.par - 1)
    for k, g in x.groupby('cc'): print(f'  {lab}, {({1: "통제 기간", 0: "통제 밖", 2: "2021년 4–7월"})[k]}: {len(g)}개, 공식환율 대비 {100*(g.close/g.official-1).mean():+.1f}%, 병행환율 대비 {r[g.index].mean():+.1f}%({r[g.index].abs().mean():.1f}%)')

# 표 밖의 본문 숫자
import statsmodels.formula.api as smf
rd = lambda f: pd.read_csv(f'{H}/data/{f}', index_col=0, parse_dates=True)
fx = pd.to_numeric(rd('ch5/korea/fred_DEXKOUS.csv').iloc[:, 0], errors='coerce').dropna()[:'2026-12-11'].asfreq('D').ffill(); fx = fx['2024-06-01':]
p = (rd('ch5/korea/upbit_KRW-USDT.csv').trade_price / fx - 1).dropna() * 100; pm = p.resample('ME').mean(); de = np.log(fx.resample('ME').last()).diff() * 100
print(f'\n제5장 제4절 원화: 평균 {p.mean():.1f}%, 최고 {pm.max():.2f}%({pm.idxmax():%Y-%m}), 최저 {pm.min():.2f}%({pm.idxmin():%Y-%m}), 절하율과 상관 {pm.corr(de):.2f}({de.notna().sum()}개월)')
l = L['2021-01-01':'2025-04-30']; d = pd.DataFrame({'w': l - l.shift(7), 'f': l.shift(-30) - l}).dropna(); r = smf.ols('f ~ w', d).fit(cov_type='HAC', cov_kwds={'maxlags': 30}); b = r.params['w']
print(f"제4장 제5절 3 모멘텀: 계수 {b:.2f}(p = {r.pvalues['w']:.1g}), 2023년 3월 제외 {smf.ols('f ~ w', d[(d.index < '2023-03-01') | (d.index > '2023-03-31')]).fit().params['w']:.2f}, 18일 환산 설명 몫 SVB {b*d.w['2023-03-13']*.6:.1f}, Terra {b*d.w['2022-05-13']*.6:.1f}")
c = pd.read_csv(f'{H}/data/ch5/daily_centralbank.csv', parse_dates=['date']); c = c[c.currency.isin(P.currency.unique()) & (c.date <= '2026-11-30')].set_index('date').groupby('currency')
m = pd.concat([c.premium_pct.resample('ME').mean(), c.official.resample('ME').last()], axis=1).reset_index().dropna(); m['dep'] = m.groupby('currency').official.transform(lambda x: np.log(x).diff() * 100); m['l1'] = m.groupby('currency').premium_pct.shift(1)
for h in range(7):
    m['y'] = m.groupby('currency').premium_pct.shift(-h) - m.l1; b, q, n = fe(m, 'y', ['dep']); print(f'국지투영 h={h}: {b[0]:+.2f} (p = {q[0]:.3f}), N {n}')
for k, g in P.groupby('currency'):
    if len(g) >= 28: r = smf.ols('premium_pct ~ infl', g).fit(cov_type='HAC', cov_kwds={'maxlags': 6}); print(f"국가별 물가 기울기 {k}: {r.params['infl']:+.3f} (p = {r.pvalues['infl']:.3f}), N {len(g)}")
a = rd('ch5/parallel_ARS.csv'); a['r'] = 100 * (a.close / a.par - 1)
for d in ('2023-12-13', '2025-04-14'):
    d = T(d); x = a[(a.index >= d - pd.Timedelta(days=30)) & (a.index <= d + pd.Timedelta(days=30)) & (a.index != d)].copy(); x['post'] = (x.index > d) * 1.; r = smf.ols('r ~ post', x).fit(cov_type='HAC', cov_kwds={'maxlags': 5}); g = x.groupby('post').r.mean(); print(f"blue 대비 {d.date()}: {g[0.]:+.1f}% → {g[1.]:+.1f}% (p = {r.pvalues['post']:.2f})")
