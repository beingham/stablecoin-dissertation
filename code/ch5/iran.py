"""표 5.10의 이란: USDT 시세를 자유시장 달러 환율과 비교한다. 실행: python code/ch5/iran.py"""
import pathlib
import numpy as np, pandas as pd, statsmodels.formula.api as smf
H = pathlib.Path(__file__).resolve().parents[2]; rd = lambda f, c='date': pd.read_csv(H/'data/ch5'/f, parse_dates=[c]).set_index(c)
def show(l, g): print(f'{l}: {len(g)}일({g.index[0]:%Y-%m-%d}~{g.index[-1]:%Y-%m-%d}), 평균 {g.mean():+.2f}%, 절대 {g.abs().mean():.2f}%, 최소 {g.min():.1f}, 최대 {g.max():.1f}, 2% 이내 {100*(g.abs() <= 2).mean():.0f}%, 5% 이내 {100*(g.abs() <= 5).mean():.0f}%')
ir = rd('iran_daily.csv')
for k, n in (('bonbast', 'Bonbast 자유시장'), ('tgju', 'TGJU 자유시장')): show('이란 USDT 대 ' + n, (100 * (ir.usdt / ir[k] - 1)).dropna())
print(f'이란 자유시장 환율 {ir.bonbast.dropna().iloc[0]:,.0f} → {ir.bonbast.dropna().iloc[-1]:,.0f}리알')
l = np.log(ir[['usdt', 'bonbast']].dropna()).asfreq('D')
for k in (5, 10):
    e = (100 * (l - l.shift(k))).dropna(); r = smf.ols('usdt ~ bonbast', e).fit(cov_type='HAC', cov_kwds={'maxlags': k}); print(f'이란 {k}일 변화 회귀: 계수 {r.params.iloc[1]:.2f}(se {r.bse.iloc[1]:.2f}, p {r.pvalues.iloc[1]:.2g}), R2 {r.rsquared:.2f}, N {int(r.nobs)}')
