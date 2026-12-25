"""trade_share.py - 거래 비중: 표 5.9의 거래 비중과 거래량, 통제 기간 비중 차이, USDT와 USDC 시세 차이.
원자료는 code/notebooks/제5장_거래비중_Colab.ipynb로 2026-12-25에 받았다(2026-12-18까지).  실행: python code/ch5/trade_share.py"""
import os, glob, numpy as np, pandas as pd, statsmodels.formula.api as smf
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); T = pd.Timestamp
A = pd.concat([pd.read_csv(f, parse_dates=['date']).assign(market=os.path.basename(f)[:-7].replace('_', ':')) for f in sorted(glob.glob(f'{H}/data/ch5/volume/*.csv.gz'))]); A['cur'] = A.market.str[-3:]
P = lambda v: A.pivot_table(index=['market', 'cur', 'date'], columns='asset', values=v).reset_index()
W, CL, Q = P('quote_vol'), P('close'), P('base_vol')
gap = W[(W.market == 'Binance:NGN') & W.BTC.isna() & W.USDT.notna()].date; print(f'나이지리아 BTC 시장 자료가 없는 날: {len(gap)}일, {gap.min():%Y-%m-%d}–{gap.max():%Y-%m-%d}')
print('러시아 루블 USDT 시장의 마지막 날:', A[(A.market == 'Binance:RUB') & (A.asset == 'USDT')].date.max().date(), '(논문의 프리미엄 표본은 ECB 고시가 멈춘 2022-03까지)')
B = W.dropna(subset=['USDT', 'BTC']).copy(); B['share'] = 100 * B.USDT / (B.USDT + B.BTC)
print('\n표 5.9 거래 비중(사건 전 30일, 다음 날부터 30일의 일평균)과 USDT 거래량')
for n, c, d in (('아르헨티나 대폭 절하', 'ARS', '2023-12-13'), ('아르헨티나 cepo 해제', 'ARS', '2025-04-14'), ('나이지리아 환율 단일화', 'NGN', '2023-06-14'), ('우크라이나 고정환율 조정', 'UAH', '2022-07-21'), ('우크라이나 관리변동 전환', 'UAH', '2023-10-03')):
    d = T(d); win = lambda x: x[(x.market == f'Binance:{c}') & x.date.between(d - pd.Timedelta(days=30), d + pd.Timedelta(days=30)) & (x.date != d)].assign(post=lambda z: (z.date > d) * 1.)
    x, v = win(B), win(Q); v['l'] = np.log(v.USDT); p = lambda f, z: smf.ols(f, z).fit(cov_type='HAC', cov_kwds={'maxlags': 5}); a, b = p('share ~ post', x), p('l ~ post', v); g = x.groupby('post').share
    print(f"  {n}: {g.mean()[0.]:.1f}% → {g.mean()[1.]:.1f}% (p = {a.pvalues['post']:.3f}), 관측 {g.size()[0.]}일/{g.size()[1.]}일, USDT 거래량 로그 변화 {b.params['post']:+.2f} (p = {b.pvalues['post']:.2f}, {len(v)}일)")
B['m'] = B.date + pd.offsets.MonthEnd(0); M = B.groupby(['market', 'cur', 'm'])[['USDT', 'BTC']].sum().reset_index(); M = M[M.USDT > 0]; M['share'] = 100 * M.USDT / (M.USDT + M.BTC)
CC = {'ARS': ('2019-09-01', '2025-04-13'), 'NGN': ('2019-01-01', '2023-06-13'), 'UAH': ('2022-02-24', '2023-10-02'), 'RUB': ('2022-02-28', '2099-12-31')}
M['cc'] = [float(c in CC and T(CC[c][0]) <= d <= T(CC[c][1])) for c, d in zip(M.cur, M.m)]; N = M[(M.cur != 'RUB') | (M.m <= '2022-03-31')]
print('\n통제 기간의 USDT 비중 차이(시장·월 고정효과)')
for lab, d in (('논문 표본(러시아 2022-03까지)', N), ('나이지리아 제외', N[N.cur != 'NGN']), ('러시아 전체 기간', M), ('러시아 전체 기간, 나이지리아 제외', M[M.cur != 'NGN'])):
    f = lambda g: smf.ols('share ~ cc + C(market) + C(m)', d).fit(cov_type='cluster', cov_kwds={'groups': d[g].factorize()[0]}); a, b = f('m'), f('cur'); print(f"  {lab}: {a.params['cc']:+.1f}%p, p 날짜 {a.pvalues['cc']:.3f}, 통화 {b.pvalues['cc']:.3f}, N {len(d)}")
n = M[M.cur == 'NGN']; a, b = n[n.m < '2023-06-01'], n[n.m > '2023-06-30']; print(f"\n나이지리아 월별 비중: {a.m.min():%Y-%m}–{a.m.max():%Y-%m} {a.share.mean():.0f}%({len(a)}개월), {b.m.min():%Y-%m}–{b.m.max():%Y-%m} {b.share.mean():.0f}%({len(b)}개월)")
print('\nUSDT와 USDC의 현지 프리미엄(바이낸스, 공식환율 대비)')
off = pd.read_csv(f'{H}/data/ch5/daily_centralbank.csv', parse_dates=['date']).rename(columns={'currency': 'cur'})[['cur', 'date', 'official']]
for c, d in CL[CL.market.str.startswith('Binance')].dropna(subset=['USDT', 'USDC']).merge(off, on=['cur', 'date']).groupby('cur'): a, b = 100 * (d.USDT / d.official - 1), 100 * (d.USDC / d.official - 1); print(f'  {c}: 평균 차이 {(a - b).mean():+.2f}%p, 상관 {a.corr(b):.3f}, {len(d)}일')
