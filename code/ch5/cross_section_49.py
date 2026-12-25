# 표 5.11: 나라 간 비교. USDT P2P 프리미엄과 자본개방 지수(Chinn-Ito), 물가
import os, numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
s = pd.read_csv(f'{R}/data/ch5/cross/cross_section.csv').set_index('currency')
def ols(d, xs):   # HC3 표준오차
    X = np.column_stack([np.ones(len(d))] + [d[x] for x in xs]); y = d['y'].values; I = np.linalg.inv(X.T @ X); b = I @ X.T @ y
    h = np.einsum('ij,jk,ik->i', X, I, X); e = (y - X @ b) / (1 - h); se = np.sqrt(np.diag(I @ (X.T * e**2) @ X @ I))
    return b, se, 2 * stats.t.sf(abs(b / se), len(d) - X.shape[1])
B = s.drop(['SDG', 'YER']); old = 'ARS NGN UAH RUB BOB TRY BRL COP MXN ZAR IDR'.split()
S = {'기준(수단·예멘 제외)': B, '예멘 포함': s.drop('SDG'), '알제리·리비아도 제외': B.drop(['DZD', 'LYD']), '2023년 지수만': B[B.ka_year == 2023], '제5장 기존 통화 제외': B[~B.index.isin(old)], '20일 이상 관측': B[B.days >= 20]}
out = []
for n, d in S.items():
    a = d.dropna(subset=['closed']); b, se, p = ols(a, ['closed']); r = stats.spearmanr(a.y, a.closed); c = d.dropna(subset=['closed', 'pi']); b2, se2, p2 = ols(c, ['closed', 'pi']); r2 = stats.spearmanr(c.y, c.pi)
    out.append(dict(표본=n, 폐쇄도_단독=b[1], p=p[1], 순위상관=r[0], p_순위=r[1], N=len(a), 폐쇄도_물가통제=b2[1], p_폐쇄도=p2[1], 물가=b2[2], p_물가=p2[2], 물가_순위상관=r2[0], p_물가순위=r2[1], N2=len(c)))
out = pd.DataFrame(out); print(out.round(4).to_string(index=False)); out.to_csv(f'{R}/results/ch5/cross_section_49.csv', index=False)
q = B.dropna(subset=['ka_open']); g = pd.cut(q.ka_open, [-1, .17, .6, 1.01], labels=['낮음', '중간', '높음'])
print(q.groupby(g, observed=True).prem.agg(['size', 'median', 'min', 'max']).round(2), (q.prem > 5).groupby(g, observed=True).sum()); print('낮음 대 높음 만-휘트니 p', stats.mannwhitneyu(q.prem[g == '낮음'], q.prem[g == '높음']).pvalue)
L = [ols(q.drop(c), ['closed']) for c in q.index]; print('한 나라씩 제외: 계수', min(x[0][1] for x in L), max(x[0][1] for x in L), '최대 p', max(x[2][1] for x in L))
