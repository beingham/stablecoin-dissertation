"""제4장 제5절 9: Terra 때(2022년 5월) 트론의 USDT 감소를 거래소 지갑과 그 밖으로 나눈다. 이체 기록의 순변화이며, SVB 때를 같은 방법으로 계산해 DefiLlama와 비교한다."""
import pathlib, pandas as pd
D = pathlib.Path(__file__).resolve().parents[2]/'data/ch4'; X = D/'exchange'
TREASURY = '66426c7ac3d98b29191063833345b6bc540d7278'   # Tether 보관 지갑
w = pd.read_csv(X/'tron_wallets.csv'); w = w[w.source != '제외']; print('거래소 지갑', len(w), '거래소', w.name.nunique())
c = pd.read_csv(D/'usdt_by_chain.csv.gz', index_col=0)['Tron'] / 1e8
q = pd.read_csv(X/'tron_exchange_usdt.csv').pivot(index='date', columns='exchange', values='amount') / 1e8
EIGHT = ['Binance', 'OKX', 'HTX', 'Bybit', 'KuCoin', 'Bitfinex', 'Bitget', 'Gate.io']
def load(p):
    d = pd.read_csv(X/f'tron_flows_{p}.csv', dtype={'k': str}); d['day'] = d.day.str[:10]; d['net'] /= 1e8
    return d.pivot_table(index='day', columns='k', values='net', aggfunc='sum').fillna(0)
def split(P, a, z):   # a일 0시(UTC) → z일 0시
    v = P[(P.index >= a) & (P.index < z)].sum(); T = v[[k for k in v.index if k.startswith('EV_')]].sum() - v[TREASURY]
    e = pd.Series({n: v.reindex(g.key).fillna(0).sum() for n, g in w.groupby('name')}); return T, e, v
S, P = load('svb'), load('terra')
T, e, _ = split(S, '2023-03-09', '2023-03-31')
print('SVB 확인: 전체 %+.2f(DefiLlama %+.2f), 여덟 거래소 %+.2f(DefiLlama %+.2f), 모든 거래소 %+.2f' % (T, c['2023-03-31'] - c['2023-03-09'], e[EIGHT].sum(), (q.loc['2023-03-31'] - q.loc['2023-03-09']).dropna().sum(), e.sum()))
for a, z in (('2022-05-08', '2022-05-31'), ('2022-05-08', '2022-05-13'), ('2022-05-13', '2022-05-31'), ('2022-05-07', '2022-05-30'), ('2022-05-09', '2022-06-01')):
    T, e, v = split(P, a, z); print(f'Terra {a} → {z}: 전체 {T:+.2f} | 거래소 {e.sum():+.2f}({100*e.sum()/T:.0f}%) | 바이낸스 {e.Binance:+.2f} | 거래소 밖 {T-e.sum():+.2f} | DefiLlama 전체 {c.get(z, float("nan")) - c[a]:+.2f}')
    if (a, z) == ('2022-05-08', '2022-05-31'):
        u = v[[k for k in v.index if k not in set(w.key) and k != TREASURY and k != '0' * 40 and not k.startswith('EV_')]]
        print('  이름을 모르는 큰 주소 %d개 합계 %+.2f, 모두 거래소로 보면 거래소 밖 %+.2f' % (len(u), u.sum(), T - e.sum() - u.sum()))
g = pd.read_csv(X/'exchange_daily.csv'); g = g[g.token == 'USDT'].set_index('date'); h = pd.read_csv(D/'usdt_by_chain.csv.gz', index_col=0)['Ethereum'] / 1e8
for n, a, z in (('Terra', '2022-05-08', '2022-05-31'), ('BUSD', '2023-02-12', '2023-03-06'), ('SVB', '2023-03-09', '2023-03-31')):   # 표 4.4 주
    x = (g.exch[z] - g.exch[a]) / 1e8; print('표 4.4 주, 이더리움 유통량(DefiLlama) 기준 %s: 전체 %+.1f, 거래소 %+.1f, 거래소 밖 %+.1f' % (n, h[z] - h[a], x, h[z] - h[a] - x))
