"""interaction.py - 표 5.7과 제5장 제5절 5의 추정: 물가×자본통제 상호작용, 통제 기간의 프리미엄 수준, 통제 기간 안의 국가별 기울기.
제5장_재추정_Colab.ipynb의 식을 저장된 월별 자료(data/ch5/panel_monthly*.csv, daily_centralbank.csv)에 그대로 다시 적용한다.  실행: python code/ch5/interaction.py"""
import os, itertools, numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); T = pd.Timestamp
rd = lambda f: pd.read_csv(f'{H}/data/ch5/{f}', parse_dates=['date'])
PD, P = (rd(f).dropna(subset=['infl', 'premium_pct']).reset_index(drop=True) for f in ('panel_monthly.csv', 'panel_monthly_long.csv'))
WIDE = {'ARS': ('2019-09-01', '2099-12-31'), 'NGN': ('2019-01-01', '2023-10-11'), 'UAH': ('2022-02-24', '2099-12-31'), 'RUB': ('2022-02-28', '2099-12-31'), 'BOB': ('2019-01-01', '2026-06-28')}
for d in (PD, P): d['cc_wide'] = [float(c in WIDE and T(WIDE[c][0]) <= t <= T(WIDE[c][1])) for c, t in zip(d.currency, d.date)]


def est(d, X, group, F=None):
    """고정효과를 뺀 OLS와 날짜·통화 군집 p, 와일드 군집 부트스트랩 p(귀무가설 부과, 모든 부호 조합)."""
    Z = pd.concat([d.premium_pct.rename('_y'), X], axis=1).astype(float)
    if F is None: Z = Z - Z.groupby(group).transform('mean'); k = X.shape[1] + group.nunique()
    else: u, s, _ = np.linalg.svd(F, full_matrices=False); Q = u[:, s > 1e-8]; res = lambda v: v - Q @ (Q.T @ v); Z = Z - Q @ (Q.T @ Z.to_numpy()); k = None
    y, M = Z.pop('_y').to_numpy(), Z.to_numpy(); gc, gd = d.currency.factorize()[0], d.date.factorize()[0]; A = np.linalg.inv(M.T @ M); b = A @ M.T @ y; n = len(y)
    def var(U, g, j):
        G = g.max() + 1; s = np.zeros((G, U.shape[1])); np.add.at(s, g, (M @ A[j])[:, None] * U); return (s ** 2).sum(0) * G / (G - 1) * ((n - 1) / (n - k) if k else 1)
    U = (y - M @ b)[:, None]; G = gc.max() + 1; W = np.array([(1., *w) for w in itertools.product((1., -1.), repeat=G - 1)]); out = {}
    for j, v in enumerate(Z.columns):
        t0 = abs(b[j]) / np.sqrt(var(U, gc, j)[0]); X0 = np.delete(M, j, 1); f = X0 @ np.linalg.lstsq(X0, y, rcond=None)[0] if X0.shape[1] else np.zeros(n); r = y - f; hit = 0
        for w in np.array_split(W, max(1, len(W) // 1000)):
            Y = f[:, None] + r[:, None] * w[:, gc].T; Y = Y if F is None else res(Y); B = A @ (M.T @ Y); hit += (abs(B[j]) >= (t0 - 1e-9) * np.sqrt(np.maximum(var(Y - M @ B, gc, j), 0))).sum()
        out[v] = (b[j], 2 * stats.norm.sf(abs(b[j]) / np.sqrt(var(U, gd, j)[0])), 2 * stats.t.sf(t0, G - 1), hit / len(W))
    return out, n


def show(lab, r, v): (b, d, c, w), n = r[0][v], r[1]; print(f'  {lab}: {b:+.3f}  p 날짜 {d:.3f} / 통화 {c:.3f} / 와일드 {w:.3f}  N {n}')
inter = lambda d, cc='cc': est(d, pd.DataFrame({'물가': d.infl, '물가×통제': d.infl * d[cc], '통제': d[cc]}), d.currency)
within = lambda d: est(d, pd.DataFrame({'물가': d.infl, '물가×통제': d.infl * d.cc}), d.currency + d.cc.astype(str))
bad = lambda d: (d.currency == 'NGN') & d.date.between('2021-04-01', '2021-07-31'); no = lambda d, c: d[d.currency != c].reset_index(drop=True); ok = lambda d: d[~bad(d)].reset_index(drop=True)

print('표 5.7 물가×자본통제')
for lab, r in (('전체', inter(PD)), ('아르헨티나 제외', inter(no(PD, 'ARS'))), ('나이지리아 제외', inter(no(PD, 'NGN'))), ('우크라이나 제외', inter(no(PD, 'UAH'))), ('나이지리아 2021년 4–7월 제외', inter(ok(PD))),
               ('넓은 통제 정의', inter(PD, 'cc_wide')), ('통화×통제 기간 고정효과', within(PD)), ('확장 표본(14개 통화)', inter(P)), ('확장 표본, 아르헨티나 제외', inter(no(P, 'ARS'))), ('확장 표본, 통화×통제 기간 고정효과', within(P)),
               ('본문: 확장 표본, 아르헨티나와 나이지리아 이상 구간 제외, 통제 기간 안', within(ok(no(P, 'ARS'))))): show(lab, r, '물가×통제')

b = rd('daily_centralbank.csv'); b = b[b.currency == 'BOB'].set_index('date').premium_pct.resample('ME').mean().dropna().reset_index().assign(currency='BOB'); b['cc'] = (b.date <= '2026-06-28').astype(float)
LV = pd.concat([PD[['date', 'currency', 'premium_pct', 'cc']], b], ignore_index=True)
print('\n통제 기간의 프리미엄 수준 차이(%p)')
lev = lambda d, F=None: est(d, pd.DataFrame({'통제': d.cc}), d.currency, F=F); FE = lambda d: np.hstack([pd.get_dummies(d.currency).astype(float), pd.get_dummies(d.date).astype(float)])
for lab, r in (('기준 표본', lev(PD)), ('볼리비아 추가', lev(LV)), ('볼리비아 추가, 나이지리아 이상 구간 제외', lev(ok(LV))), ('기준 표본, 월 고정효과 추가', lev(PD, FE(PD))), ('볼리비아 추가, 월 고정효과 추가', lev(LV, FE(LV)))): show(lab, r, '통제')
print('\n통제 여부별 평균 프리미엄(%)'); print(LV[LV.currency.isin(WIDE)].groupby(['currency', 'cc']).premium_pct.agg(['size', 'mean']).round(1).to_string())
print('\n통제 기간 안의 국가별 물가 기울기(HAC 6개월)')
for lab, d in (('기준 표본', PD), ('나이지리아 이상 구간 제외', ok(PD)), ('확장 표본, 이상 구간 제외', ok(P))):
    for c in ('ARS', 'NGN', 'UAH', 'BOB'):
        x = d[(d.currency == c) & (d.cc == 1)].sort_values('date').reset_index(drop=True); x['t'] = range(len(x))
        if len(x): q = [smf.ols(f, x).fit(cov_type='HAC', cov_kwds={'maxlags': 6}) for f in ('premium_pct ~ infl', 'premium_pct ~ infl + t')]; print(f"  {lab}, {c}: {q[0].params['infl']:+.2f} (p = {q[0].pvalues['infl']:.3f}), 추세 포함 {q[1].params['infl']:+.2f} (p = {q[1].pvalues['infl']:.3f}), N {len(x)}")
