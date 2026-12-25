"""제4장 제5절 9: 트론의 USDT 유통량을 거래소 보유분(DefiLlama 거래소 자산)과 그 밖으로 나눈다. Terra(2022년 5월)는 기록이 없다."""
import pathlib, numpy as np, pandas as pd
D = pathlib.Path(__file__).resolve().parents[2]/'data/ch4'
p = pd.read_csv(D/'exchange/tron_exchange_usdt.csv').pivot(index='date', columns='exchange', values='amount') / 1e8
t = pd.read_csv(D/'exchange/tron_usdt_total.csv').set_index('date').tron_usdt_total / 1e8; c = pd.read_csv(D/'usdt_by_chain.csv.gz', index_col=0)['Tron'] / 1e8
q = p.loc['2023-02-01':'2023-04-15']; q = q.dropna(axis=1); print('거래소', len(q.columns), list(q.columns), '빠진 날', 74 - len(q)); T = t.reindex(q.index); print('기존 트론 유통량과 최대 차이 %.3f%%' % (100 * (T / c.reindex(q.index) - 1).abs().max()))
E = q.sum(axis=1)
def row(l, a, z):
    x = {'전체': T, '거래소': E, '바이낸스': q['binance-cex'], '거래소 밖': T - E}
    print(l, a, '→', z, ' | '.join(f'{k} {v[a]:.1f} → {v[z]:.1f} ({v[z]-v[a]:+.1f}, {100*(v[z]/v[a]-1):+.1f}%)' for k, v in x.items()), f'| 거래소 밖 몫 {100*(1-(E[z]-E[a])/(T[z]-T[a])):.0f}%')
row('BUSD', '2023-02-12', '2023-03-06'); row('SVB', '2023-03-09', '2023-03-31')
for a, z in (('2023-02-12', '2023-03-03'), ('2023-02-12', '2023-03-09'), ('2023-03-09', '2023-03-13'), ('2023-03-13', '2023-03-31'), ('2023-03-09', '2023-04-15'), ('2023-03-08', '2023-03-30')): row('참고', a, z)
print(pd.DataFrame({'전체': T, '거래소': E, '밖': T - E, '바이낸스': q['binance-cex']}).loc['2023-02-28':'2023-04-02'].round(1).to_string())
g = pd.read_csv(D/'exchange/exchange_daily.csv').set_index(['date', 'token'])
for n, a, z in (('BUSD', '2023-02-12', '2023-03-06'), ('SVB', '2023-03-09', '2023-03-31')):
    e = [(g.loc[(k, 'USDT'), 'outside'] - g.loc[(a, 'USDT'), 'outside']) / 1e8 for k in (z,)][0]; o = (T - E)[z] - (T - E)[a]; w = [(g.loc[(k, 'USDT'), 'supply']) / 1e8 for k in (a, z)]; print(n, f'두 체인 합계 USDT {w[1]-w[0]+T[z]-T[a]:+.1f}, 거래소 밖 {e+o:+.1f}')
