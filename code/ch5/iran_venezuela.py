"""표 5.10의 이란과 제5장 제5절 10의 베네수엘라: USDT 시세를 자유시장 달러 환율, 공식환율과 비교한다. 실행: python code/ch5/iran_venezuela.py"""
import io, contextlib, pathlib, runpy
import numpy as np, pandas as pd, statsmodels.formula.api as smf
H = pathlib.Path(__file__).resolve().parents[2]; rd = lambda f, c='date': pd.read_csv(H/'data/ch5'/f, parse_dates=[c]).set_index(c)
def show(l, g): print(f'{l}: {len(g)}일({g.index[0]:%Y-%m-%d}~{g.index[-1]:%Y-%m-%d}), 평균 {g.mean():+.2f}%, 절대 {g.abs().mean():.2f}%, 최소 {g.min():.1f}, 최대 {g.max():.1f}, 2% 이내 {100*(g.abs() <= 2).mean():.0f}%, 5% 이내 {100*(g.abs() <= 5).mean():.0f}%')
ir = rd('iran_daily.csv')
for k, n in (('bonbast', 'Bonbast 자유시장'), ('tgju', 'TGJU 자유시장')): show('이란 USDT 대 ' + n, (100 * (ir.usdt / ir[k] - 1)).dropna())
print(f'이란 자유시장 환율 {ir.bonbast.dropna().iloc[0]:,.0f} → {ir.bonbast.dropna().iloc[-1]:,.0f}리알')
l = np.log(ir[['usdt', 'bonbast']].dropna()).asfreq('D')
for k in (5, 10):
    e = (100 * (l - l.shift(k))).dropna(); r = smf.ols('usdt ~ bonbast', e).fit(cov_type='HAC', cov_kwds={'maxlags': k}); print(f'이란 {k}일 변화 회귀: 계수 {r.params.iloc[1]:.2f}(se {r.bse.iloc[1]:.2f}, p {r.pvalues.iloc[1]:.2g}), R2 {r.rsquared:.2f}, N {int(r.nobs)}')
v = rd('venezuela_daily.csv'); g = 100 * (v.usdt / v.bcv - 1); show('베네수엘라 USDT 대 공식환율', g)
q = rd('venezuela_cpi.csv', 'month')['index']; inf = 100 * q.pct_change(12); m = g.resample('MS').mean(); t = pd.DataFrame({'premium_pct': m, 'infl': inf}).dropna(); print(t.round(1).to_string()); print('월별 상관', round(t.corr().iloc[0, 1], 2), 'N', len(t))
with contextlib.redirect_stdout(io.StringIO()): I = runpy.run_path(str(H/'code/ch5/interaction.py'))
a = t.reset_index(names='date'); a['date'] += pd.offsets.MonthEnd(0); a = a.assign(currency='VES', cc=1.0, cc_wide=1.0)
cols = ['date', 'currency', 'premium_pct', 'infl', 'cc', 'cc_wide']; X = pd.concat([I['P'][cols], a[cols]], ignore_index=True)
for lab, d in (('확장 표본(14개 통화)', I['P']), ('베네수엘라 추가(15개 통화)', X)):
    r, n = I['inter'](d); print(lab, 'N', n, {k: tuple(round(float(z), 3) for z in x) for k, x in r.items()})
