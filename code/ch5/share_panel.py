"""share_panel.py - 표 5.3과 표 5.8을 저장된 원자료만으로 다시 계산한다.
물가·GDP·유로와 파운드 환율은 제5장_물가자료_Colab.ipynb로 2026-12-25에 받았다(data/ch5/prices).  실행: python code/ch5/share_panel.py"""
import os, glob, numpy as np, pandas as pd, statsmodels.formula.api as smf
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'ch5'); T = pd.Timestamp
rd = lambda f: pd.read_csv(f'{H}/{f}', index_col=0, parse_dates=True)
yoy = lambda s: (np.log(s) - np.log(s).shift(12)) * 100

print('표 5.3 8개국의 물가상승률(FRED의 OECD 계열, 2019-01부터)'); F = rd('prices/fred_cpi_8.csv')
for i, n in (('TUR', '튀르키예'), ('CHL', '칠레'), ('BRA', '브라질'), ('IND', '인도'), ('MEX', '멕시코'), ('ZAF', '남아프리카공화국'), ('IDN', '인도네시아'), ('KOR', '한국')):
    g = yoy(F[f'{i}CPIALLMINMEI'].dropna().resample('ME').last())['2019-01-01':].dropna(); print(f'  {n}: {g.index[0]:%Y-%m}–{g.index[-1]:%Y-%m}, 평균 {g.mean():.1f}%, 최고 {g.max():.1f}%')

# 월별 패널: 바이낸스는 공식환율이 있는 날, 다른 거래소는 USDT와 BTC가 모두 있는 날의 거래대금을 합한다
off = pd.read_csv(f'{H}/daily_centralbank.csv', parse_dates=['date'])
A = pd.concat([pd.read_csv(f, parse_dates=['date']).assign(market=os.path.basename(f)[:-7].replace('_', ':')) for f in sorted(glob.glob(f'{H}/volume/*.csv.gz'))])
W = A.pivot_table(index=['market', 'date'], columns='asset', values='quote_vol').reset_index(); W = W[W.date.between('2019-01-01', '2026-12-18')]; W['cur'] = W.market.str[-3:]; W['venue'] = W.market.str.split(':').str[0]
days = set(zip(off.currency, off.date)); W = W[np.where(W.venue == 'Binance', [k in days for k in zip(W.cur, W.date)], W.USDT.notna() & W.BTC.notna())]; W['m'] = W.date + pd.offsets.MonthEnd(0)
M = W.groupby(['market', 'cur', 'venue', 'm'])[['USDT', 'BTC']].sum(min_count=1).reset_index(); M = M[(M.USDT > 0) & (M.BTC > 0)]; M['share'] = 100 * M.USDT / (M.USDT + M.BTC)
ISO = {'ARS': 'ARG', 'BRL': 'BRA', 'IDR': 'IDN', 'MXN': 'MEX', 'NGN': 'NGA', 'PLN': 'POL', 'RON': 'ROU', 'RUB': 'RUS', 'TRY': 'TUR', 'UAH': 'UKR', 'ZAR': 'ZAF', 'KRW': 'KOR', 'EUR': 'DEU', 'GBP': 'GBR'}      # 유로는 독일 물가로 근사
I, G = yoy(rd('prices/cpi_14.csv')), pd.read_csv(f'{H}/prices/gdp_usd.csv', index_col=0)
fx = {c: d.set_index('date').official.resample('ME').last() for c, d in off.groupby('currency')} | {c: s for c, s in rd('prices/fx_eur_gbp.csv').items()}; k = rd('korea/fred_DEXKOUS.csv').iloc[:, 0]; fx['KRW'] = pd.to_numeric(k, errors='coerce').dropna().resample('ME').last()
M['infl'] = [I[ISO[c]].get(d, np.nan) for c, d in zip(M.cur, M.m)]
CC = {'ARS': ('2019-09-01', '2025-04-13'), 'NGN': ('2019-01-01', '2023-06-13'), 'UAH': ('2022-02-24', '2023-10-02'), 'RUB': ('2022-02-28', '2099-12-31')}
M['cc'] = [int(c in CC and T(CC[c][0]) <= d <= T(CC[c][1])) for c, d in zip(M.cur, M.m)]
gdp = lambda c, y: np.nan if c == 'ZAR' else G.loc[min(y, 2025), ISO[c]]      # 논문을 실행할 때 남아공 GDP는 받아지지 않았다
M['lvol'] = np.log([u / fx[c].get(d, np.nan) * 12 / gdp(c, d.year) for u, c, d in zip(M.USDT, M.cur, M.m)])
def fe(lab, d, y='share'):
    d = d.dropna(subset=[y, 'infl']); a, b = (smf.ols(f'{y} ~ infl + C(market) + C(m)', d).fit(cov_type='cluster', cov_kwds={'groups': d[g].factorize()[0]}) for g in ('m', 'cur'))
    print(f"  {lab}: {a.params['infl']:+.4f}, p 날짜 {a.pvalues['infl']:.3f}, 통화 {b.pvalues['infl']:.3f}, N {len(d)}")
print('\n표 5.8 USDT 거래 비중과 물가'); ta = ~M.cur.isin(['TRY', 'ARS'])
fe('시장·월 고정효과, 전체', M); fe('자본통제 기간 제외', M[M.cc == 0]); fe('튀르키예·아르헨티나 제외', M[ta]); fe('국내 거래소만', M[M.venue != 'Binance']); fe('GDP 대비 거래대금(로그)', M, 'lvol')
X = M.groupby(['market', 'cur', 'venue'])[['share', 'infl']].mean().reset_index(); X['l'] = np.log(X.infl)
for lab, d, f in (('국가 간(시장 평균, 로그 물가)', X, 'share ~ l'), ('국가 간, 거래소 고정효과', X, 'share ~ l + C(venue)'), ('국가 간, 튀르키예·아르헨티나 제외', X[~X.cur.isin(['TRY', 'ARS'])], 'share ~ l')):
    r = smf.ols(f, d).fit(cov_type='HC3'); print(f"  {lab}: {r.params['l']:+.3f}, p(HC3) {r.pvalues['l']:.3f}, N {len(d)}")
fe('본문 확인: 유로(독일 물가) 제외', M[M.cur != 'EUR'])
print('\n시장별'); print(M.groupby('market').agg(개월=('share', 'size'), 비중=('share', 'mean'), 물가=('infl', 'mean')).round(2).to_string())
