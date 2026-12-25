"""표 5.10 나이지리아: 바이낸스 USDT/NGN과 Nairametrics가 보도한 일별 병행환율(2022-06-2023-06) 비교"""
import numpy as np, pandas as pd, pathlib
import statsmodels.formula.api as smf
H = pathlib.Path(__file__).resolve().parents[2]
n = pd.read_csv(H/'data/ch5/nairametrics_daily.csv', parse_dates=['date']).set_index('date')
d = pd.read_csv(H/'data/ch5/daily_premium.csv', parse_dates=['date']); d = d[d.currency == 'NGN'].set_index('date')
prev = n.parallel.shift(1); chk = n.previous.notna() & prev.notna()
n['ok'] = ~(chk & (abs(n.previous / prev - 1) > .01))
print(f'보도 {len(n)}일, 전 거래일 값 대조 가능 {chk.sum()}일, 정확히 같음 {(n.previous[chk] == prev[chk]).sum()}일, 1% 넘게 다름 {(~n.ok).sum()}일', list(n.index[~n.ok].strftime('%Y-%m-%d')))
x = n.join(d[['close', 'official']], how='inner'); x['cc'] = (x.index < '2023-06-14').astype(int)
x['gap'] = 100 * (x.close / x.parallel - 1); x['prem'] = 100 * (x.close / x.official - 1)
def show(l, g): print(f'{l}: {len(g)}일, 공식환율 대비 {g.prem.mean():+.1f}%, 병행환율 대비 {g.gap.mean():+.1f}%(절대 {g.gap.abs().mean():.1f}%, 중앙값 {g.gap.median():+.1f}%, 최소 {g.gap.min():.1f}, 최대 {g.gap.max():.1f}), 2% 이내 {100*(g.gap.abs() <= 2).mean():.0f}%, 5% 이내 {100*(g.gap.abs() <= 5).mean():.0f}%')
c = x[x.cc == 1]; show('통제 기간', c); show('단일화 뒤', x[x.cc == 0]); show('통제, 값이 이어지는 날만', c[c.ok]); show('통제, 2022-11 제외', c[c.index.strftime('%Y-%m') != '2022-11']); show('2022-11', c[c.index.strftime('%Y-%m') == '2022-11'])
for q, g in c.groupby(c.index.to_period('Q')): show(str(q), g)
l = np.log(c[['close', 'parallel', 'official']]); print('수준 상관', l.corr().round(2).to_string())
for k in (5, 10):
    e = l.asfreq('D').ffill(limit=4); e = (e - e.shift(k)).loc[l.index].dropna() * 100
    r = smf.ols('close ~ parallel + official', e).fit(cov_type='HAC', cov_kwds={'maxlags': k}); print(f'{k}일 변화 회귀(병행, 공식):', r.params.round(2).to_dict(), 'p', r.pvalues.round(4).to_dict(), 'N', int(r.nobs), 'R2', round(r.rsquared, 2), '상관', round(e.close.corr(e.parallel), 2))
print('가장 큰 차이'); print(c.loc[c.gap.abs().nlargest(10).index, ['close', 'parallel', 'gap']].round(1).to_string())
x.drop(columns='previous').round(4).to_csv(H/'results/ch5/nigeria_parallel_daily.csv')
