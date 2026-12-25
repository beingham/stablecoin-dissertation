# 표 4.4: 라벨이 붙은 거래소 지갑을 뺀 이더리움 유통량 변화
import os, numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
g = pd.read_csv(f'{R}/data/ch4/exchange/exchange_daily.csv').set_index(['date', 'token']); out = []
for n, a, z in [('Terra', '2022-05-08', '2022-05-31'), ('BUSD', '2023-02-12', '2023-03-06'), ('SVB', '2023-03-09', '2023-03-31')]:
    for c, m in [('전체', 'supply'), ('거래소 지갑', 'exch'), ('거래소 밖', 'outside')]:
        T, C = [g.loc[(d, 'USDT'), m] / 1e8 for d in (a, z)], [g.loc[(d, 'USDC'), m] / 1e8 for d in (a, z)]
        out.append(dict(사건=n, 구분=c, USDT_변화=T[1] - T[0], USDT_pct=100 * (T[1] / T[0] - 1), USDC_변화=C[1] - C[0], USDC_pct=100 * (C[1] / C[0] - 1), 점유율_전=100 * T[0] / (T[0] + C[0]), 점유율_후=100 * T[1] / (T[1] + C[1]), 로그비율=100 * (np.log(T[1] / C[1]) - np.log(T[0] / C[0]))))
out = pd.DataFrame(out); print(out.round(2).to_string(index=False)); out.to_csv(f'{R}/results/ch4/exchange_wallets.csv', index=False)
for k in ('usdt', 'usdc'):   # DefiLlama 이더리움 유통량과 대조
    d = pd.read_csv(f'{R}/data/ch4/{k}_by_chain.csv.gz', index_col=0)['Ethereum']; v = g.xs(k.upper(), level='token').supply; m = v.index.intersection(d.index); x = v[m] / d[m] - 1
    print(k, len(m), '차이 중앙값 %.2f%%, 최대 %.2f%%' % (100 * x.abs().median(), 100 * x.abs().max()))
