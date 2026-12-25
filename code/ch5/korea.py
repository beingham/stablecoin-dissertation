"""korea.py - 표 5.2와 제5장 제5절 3(한국 예측 회귀)을 저장된 FRED·업비트 자료로 다시 계산한다.
원자료는 code/notebooks/제5장_한국_FRED_Colab.ipynb로 2026-12-25에 받았다.  실행: python code/ch5/korea.py"""
import os, numpy as np, pandas as pd, statsmodels.formula.api as smf
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); D = os.path.join(H, 'data/ch5/korea/')
END, KRW_END = '2026-12-16', '2026-12-11'   # 논문의 자료 수집일과 그때 FRED 환율의 마지막 날
rd = lambda f: pd.read_csv(D + f, index_col=0, parse_dates=True)
fred = lambda s: pd.to_numeric(rd(f'fred_{s}.csv').iloc[:, 0], errors='coerce').dropna()
BTC, KRW = fred('CBBTCUSD'), fred('DEXKOUS'); UP = {m: rd(f'upbit_{m}.csv') for m in ('KRW-BTC', 'KRW-USDT', 'KRW-USDC')}
def run(end, krw_end):
    kr = KRW[:krw_end]; k = pd.DataFrame({'krw': kr.asfreq('D').ffill(), 'btc': BTC[:end].asfreq('D').ffill()})
    for m, c in (('KRW-BTC', 'btc'), ('KRW-USDT', 'usdt'), ('KRW-USDC', 'usdc')): k['p_' + c], k['v_' + c] = UP[m]['trade_price'][:end], UP[m]['candle_acc_trade_price'][:end]
    k['p_btc'] = (k.p_btc / (k.btc * k.krw) - 1) * 100
    for c in ('usdt', 'usdc'): k['p_' + c] = (k['p_' + c] / k.krw - 1) * 100
    k = k.loc['2017-10-01':]; d = k.dropna(subset=['p_btc', 'p_usdt']); h = smf.ols('p_usdt ~ p_btc', d).fit(cov_type='HAC', cov_kwds={'maxlags': 10})
    m = pd.DataFrame({'p_btc': k.p_btc.resample('ME').mean(), 'dep': np.log(k.krw.resample('ME').last()).diff() * 100}).dropna(); b = smf.ols('p_btc ~ dep', m).fit(cov_type='HAC', cov_kwds={'maxlags': 3})
    s = pd.DataFrame({'dn': (np.log(kr).diff() * 100).shift(-1)}); z = k[['p_usdt', 'p_btc', 'p_usdc']].join(s, how='inner').dropna(subset=['p_usdt', 'p_btc', 'dn']).copy()
    z['resid'] = smf.ols('p_usdt ~ p_btc', z).fit().resid; F = lambda f: smf.ols(f, z).fit(cov_type='HAC', cov_kwds={'maxlags': 5}); r1, r2, r3 = F('dn ~ p_usdt'), F('dn ~ p_usdt + p_btc'), F('dn ~ resid')
    u = k.dropna(subset=['p_usdt', 'p_usdc']); v = k.loc['2024-07-01':, ['v_btc', 'v_usdt', 'v_usdc']].sum(); pass
    return {'USDT·BTC 프리미엄 상관': d.p_usdt.corr(d.p_btc), '일수': len(d), '회귀계수': h.params['p_btc'], 'R²': h.rsquared, 'BTC 프리미엄 평균': k.p_btc.mean(), 'BTC 프리미엄 최고': k.p_btc.max(),
            '월별 상관(원화 절하)': m.p_btc.corr(m.dep), '월수': len(m), '월별 회귀계수': b.params['dep'], '월별 p': b.pvalues['dep'], 'USDT 거래대금 비중': 100 * v.v_usdt / v.sum(), 'USDC 거래대금 비중': 100 * v.v_usdc / v.sum(),
            '예측: 영업일': len(z), '예측: USDT 계수': r1.params['p_usdt'], '예측: p': r1.pvalues['p_usdt'], 'BTC 함께: USDT 계수': r2.params['p_usdt'], 'BTC 함께: p': r2.pvalues['p_usdt'], '달러 수요분 p': r3.pvalues['resid'],
            'USDT 평균(USDC 있는 날)': u.p_usdt.mean(), 'USDC 평균': u.p_usdc.mean(), 'USDT·USDC 상관': u.p_usdt.corr(u.p_usdc), 'USDC 있는 날 수': len(u), 'USDT/(USDT+USDC) 거래대금': 100 * u.v_usdt.sum() / (u.v_usdt.sum() + u.v_usdc.sum())}
PAPER = [0.75, 918, 0.54, 0.56, 1.91, 57.8, -0.04, 110, -0.05, 0.53, 33.1, 0.4, 627, 0.029, 0.014, 0.013, 0.54, 0.54, 0.98, 0.99, 0.998, 834, 98.7]
a = run(END, KRW_END); T = pd.DataFrame({'논문': PAPER, f'재계산(~{END})': list(a.values()), '재계산(최근까지)': list(run(None, None).values())}, index=a.keys()).round(4)
T.to_csv(os.path.join(H, 'results/ch5/korea_comparison.csv')); print(T.to_string(float_format=lambda x: f'{x:.3f}'))
