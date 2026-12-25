"""domestic_venues.py - 제5장 제5절 11 국내 거래소와 P2P 확인 (BtcTurk, Mercado Bitcoin, Bitkub)
저장된 자료(data/ch5/domestic)로 논문의 수치를 모두 다시 계산한다. 자료 수집은 code/notebooks/제5장_국내거래소_Colab.ipynb."""
import os, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings('ignore'); pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30); pd.set_option('display.max_rows', 200)
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); IN = f'{H}/data/ch5/domestic'; OUT = f'{H}/results/ch5/domestic'; os.makedirs(OUT, exist_ok=True)
START, END, HAC_LAG = pd.Timestamp('2020-01-01'), pd.Timestamp('2026-12-20'), 6
VENUE = {'TRY': 'BtcTurk', 'BRL': 'MercadoBitcoin', 'THB': 'Bitkub'}
V, FX, CPI, BIN = (pd.read_csv(f'{IN}/{n}.csv') for n in ('domestic_venues_daily', 'official_fx_daily', 'cpi_monthly', 'binance_spot_daily'))
# 3. 자료 점검과 월별 패널
for x in (V, FX, CPI, BIN): x['date'] = pd.to_datetime(x['date'])
V = V[(V.date >= START) & (V.date <= END)].drop_duplicates(['currency', 'asset', 'date'], keep='last')
def fxs(cur):          # 주말과 휴일은 직전 고시값(최대 5일)
    s = FX[FX.currency == cur].drop_duplicates('date').set_index('date').official.sort_index()
    return s.reindex(pd.date_range(s.index.min(), END)).ffill(limit=5) if len(s) else s
HAVE = [k for k in VENUE if set(V[V.currency == k].asset) == {'USDT', 'BTC'}]; BR = 'BRL' in HAVE
day, cover = [], []
for cur in HAVE:
    p = {a: V[(V.currency == cur) & (V.asset == a)].set_index('date').sort_index() for a in ('USDT', 'BTC')}
    d = pd.DataFrame({'close': p['USDT'].close, 'usdt': p['USDT'].close * p['USDT'].volume, 'btc': p['BTC'].close * p['BTC'].volume}).dropna()
    d['official'] = fxs(cur).reindex(d.index); d['premium'] = (d.close / d.official - 1) * 100
    far = d.premium.abs() > 20                          # 시세 오류로 보이는 날. 지우지 않고 알리기만 한다
    full = pd.date_range(d.index.min(), d.index.max())
    cover.append(dict(거래소=VENUE[cur], 시작=d.index.min().date(), 끝=d.index.max().date(), 일수=len(d), 빠진_날=len(full) - len(d), 프리미엄_20퍼센트_초과일=int(far.sum()), USDT_비중_평균=round(100 * d.usdt.sum() / (d.usdt + d.btc).sum(), 1)))
    day.append(d.assign(currency=cur).rename_axis('date').reset_index())
DAY = pd.concat(day, ignore_index=True); print(pd.DataFrame(cover).to_string(index=False))
M = DAY.assign(month=DAY.date + pd.offsets.MonthEnd(0)).groupby(['currency', 'month']).agg(premium=('premium', 'mean'), usdt=('usdt', 'sum'), btc=('btc', 'sum'), days=('date', 'size')).reset_index()
M['share'] = 100 * M.usdt / (M.usdt + M.btc)
c = CPI.assign(month=CPI.date + pd.offsets.MonthEnd(0)).sort_values('month').drop_duplicates(['currency', 'month'])
c = pd.concat([g.set_index('month').cpi.asfreq('ME').rename('cpi').to_frame().assign(currency=k) for k, g in c.groupby('currency')])
c['infl'] = c.groupby('currency').cpi.transform(lambda s: 100 * (s / s.shift(12) - 1)); c['linfl'] = c.groupby('currency').cpi.transform(lambda s: 100 * np.log(s / s.shift(12)))
M = M.merge(c.reset_index()[['currency', 'month', 'infl', 'linfl']], on=['currency', 'month'], how='left')
M['trend'] = (M.month.dt.year - 2020) * 12 + M.month.dt.month - 1
M.to_csv(f'{OUT}/monthly_panel.csv', index=False); pass
print('\n월별 표본(물가가 있는 달)')
print(M.dropna(subset=['infl']).groupby('currency').agg(시작=('month', 'min'), 끝=('month', 'max'), 월수=('month', 'size'), 물가_최소=('infl', 'min'), 물가_최대=('infl', 'max'), 비중_최소=('share', 'min'), 비중_최대=('share', 'max')).round(1).to_string())

# 4. 프리미엄 평균과 바이낸스 리라 시세와의 상관
CHK = []
def check(item, paper, new, p_paper=None, p_new=None, nd=2):
    CHK.append(dict(항목=item, 논문=paper, 새_값=None if new is None or not np.isfinite(new) else round(float(new), max(nd + 1, 3)), 논문_p=p_paper, 새_p=None if p_new is None else round(float(p_new), 4), 자리=nd))
pm = DAY.groupby('currency').premium.agg(['mean', 'median', 'std', 'count']).round(3); print(pm.to_string())
for cur, v in (('TRY', .7), ('BRL', .5), ('THB', .2)): check(f'{VENUE[cur]} 평균 프리미엄(%)', v, pm['mean'].get(cur), nd=1)
b = BIN[BIN.currency == 'TRY'].set_index('date').close
if len(b):
    t = DAY[DAY.currency == 'TRY'].set_index('date').join(b.rename('bin'), how='inner'); t['bin_premium'] = (t['bin'] / t.official - 1) * 100
    r = {'시세 수준': t.close.corr(t['bin']), '프리미엄': t.premium.corr(t.bin_premium), '일별 로그수익률': np.log(t.close).diff().corr(np.log(t['bin']).diff()), '월평균 프리미엄': t.premium.resample('ME').mean().corr(t.bin_premium.resample('ME').mean())}
    print('\nBtcTurk와 바이낸스의 상관:', {k: round(float(v), 4) for k, v in r.items()}, f'({len(t)}일)')
    check('BtcTurk–바이낸스 상관(일별 프리미엄)', .99, r['프리미엄'])
else: print('바이낸스 리라 시세가 없어 상관을 건너뜁니다.')

# 5. 물가 회귀
def ols(y, X, L, groups=None):
    """OLS. 시계열은 뉴이-웨스트(시차 L). groups(월)를 주면 월별로 점수를 더한 뒤 시차 L까지 허용(L=0은 월 군집, L>0은 드리스콜-크레이)."""
    y, X = np.asarray(y, float), np.asarray(X, float); n, k = X.shape; A = np.linalg.pinv(X.T @ X); b = A @ X.T @ y; s = X * (y - X @ b)[:, None]
    if groups is not None: s = pd.DataFrame(s).groupby(np.asarray(groups)).sum().values
    T = len(s); S = s.T @ s
    for l in range(1, L + 1): G = s[l:].T @ s[:-l]; S += (1 - l / (L + 1)) * (G + G.T)
    rank = np.linalg.matrix_rank(X); adj = n / (n - rank) if groups is None else T / (T - 1) * (n - 1) / (n - rank); df = n - rank if groups is None else T - 1
    se = np.sqrt(np.diag(A @ S @ A) * adj); return b[0], se[0], 2 * stats.t.sf(abs(b[0] / se[0]), df), n
def ts(cur, y, trend=0, L=HAC_LAG, x='infl', last=None):
    d = M[(M.currency == cur)].dropna(subset=[y, x]).sort_values('month'); d = d if last is None else d[d.month <= last]
    if (d.trend.diff().dropna() != 1).any(): print(f'   주의: {cur} 월별 자료에 빈 달이 있습니다.')
    z = (d.trend - d.trend.mean()) / 12; X = np.column_stack([d[x], np.ones(len(d))] + [z ** (i + 1) for i in range(trend)]); return ols(d[y], X, L)
def panel(curs, y='share', L=0, x='infl', month_fe=True, common=False, last=None, first=START):
    d = M[M.currency.isin(curs)].dropna(subset=[y, x]).sort_values(['currency', 'month']); d = d[d.month >= first]; d = d if last is None else d[d.month <= last]
    if common: d = d[d.groupby('month').currency.transform('size') == len(curs)]
    else: d = d[d.groupby('month').currency.transform('size') > 1]          # 월 고정효과에서 혼자인 달은 정보가 없다
    X = [d[[x]]] + [pd.get_dummies(d.currency, drop_first=True, dtype=float), pd.get_dummies(d.month, dtype=float)]
    return ols(d[y], np.column_stack([np.asarray(q) for q in X]), L, d.month.values)
def diff(a='TRY', b='THB', y='share', L=HAC_LAG, x='infl', last=None):
    w = M.pivot(index='month', columns='currency', values=[y, x]); d = pd.DataFrame({'y': w[y][a] - w[y][b], 'x': w[x][a] - w[x][b]}).dropna(); d = d if last is None else d[d.index <= last]
    return ols(d.y, np.column_stack([d.x, np.ones(len(d))]), L)
MAIN = [('튀르키예 프리미엄 ~ 물가 + 추세', ts('TRY', 'premium', 1), .017, .001, 3), ('튀르키예 USDT 비중 ~ 물가 + 추세', ts('TRY', 'share', 1), .50, .001, 2),
        ('태국 USDT 비중 ~ 물가 + 추세', ts('THB', 'share', 1), 3.4, .001, 1), ('튀르키예·태국, 거래소·월 고정효과', panel(['TRY', 'THB']), .11, .06, 2),
        ('튀르키예 − 태국 월별 차이', diff(), .11, .12, 2), ('브라질 추가, 거래소·월 고정효과', panel(['TRY', 'THB', 'BRL']) if BR else (np.nan, np.nan, np.nan, 0), .24, .001, 2)]
R = pd.DataFrame([dict(회귀=n, 계수=r[0], 표준오차=r[1], p=r[2], N=r[3], 논문_계수=c, 논문_p=('<0.001' if i in (1, 2) else pp)) for i, (n, r, c, pp, nd) in enumerate(MAIN)])
for i, (n, r, c0, pp, nd) in enumerate(MAIN): check(n, c0, r[0], '<0.001' if i in (1, 2) else pp, r[2], nd)
print(f'단위: 물가 1%p당 %p. 시계열은 뉴이-웨스트 {HAC_LAG}개월, 패널은 월 군집 표준오차.\n'); print(R.round(4).to_string(index=False)); R.to_csv(f'{OUT}/regressions.csv', index=False)
k = panel(['TRY', 'THB'], common=True)[0] - diff()[0]
print(f'\n검산: 두 나라 고정효과 계수와 월별 차이 회귀 계수는 같은 달만 쓰면 같아야 합니다. 차이 {k:.1e}', '정상' if abs(k) < 1e-6 else '확인 필요')
h = M[(M.currency == 'TRY')].dropna(subset=['infl']).nlargest(1, 'infl').iloc[0]; print(f'물가가 가장 높은 달({h.month:%Y-%m}, {h.infl:.1f}%)에 계수가 뜻하는 프리미엄: {MAIN[0][1][0] * h.infl:.2f}%p')

# 6. P2P 호가와 공식환율·현물 비교
# 기존 reviewer_supplement.ipynb가 2026-12-20 12:07 UTC에 받은 호가의 중앙값(매수 화면, 매도 화면). 과거 호가는 다시 받을 수 없어 저장된 출력을 옮겼다.
P2P = pd.DataFrame({'EGP': (56.07, 56.485), 'ARS': (1757.69, 1747.75), 'TRY': (53.36, 52.305), 'UAH': (46.81, 49.12), 'VES': (1102.9945, 1098.1), 'PKR': (292.19, 292.75),
                    'KES': (130.585, 130.26), 'COP': (3429.995, 3399.305), 'LBP': (91449.995, 89555.5)}, index=['buy', 'sell']).T
P2P['mid'] = (P2P.buy + P2P.sell) / 2; D0 = pd.Timestamp('2026-12-20')
for cur, v in (('ARS', 7.9), ('TRY', 2.8), ('COP', -1.2)):
    s = fxs(cur); o = s.get(D0, np.nan) if len(s) else np.nan; x = BIN[(BIN.currency == cur) & (BIN.date == D0)].close
    P2P.loc[cur, ['official', 'gap_pct']] = o, (P2P.mid[cur] / o - 1) * 100
    if len(x): P2P.loc[cur, 'spot_vs_p2p_pct'] = (x.iloc[0] / P2P.mid[cur] - 1) * 100
    check(f'P2P 중간 호가의 공식환율 대비 괴리, {cur}(%)', v, P2P.gap_pct[cur], nd=1)
print(P2P.round(3).to_string()); P2P.to_csv(f'{OUT}/p2p_20261220.csv')
if 'spot_vs_p2p_pct' in P2P: z = P2P.spot_vs_p2p_pct.abs().max(); print(f'\n현물과 P2P의 최대 차이 {z:.2f}%'); check('현물과 P2P의 최대 차이(튀르키예, %)', 2.8, z, nd=1)

# 7. 설정을 바꿔 본 결과와 논문 값 비교
ROB = []
def rob(item, conf, r): ROB.append(dict(회귀=item, 설정=conf, 계수=r[0], p=r[2], N=r[3]))
for x, xn in (('infl', '물가 %'), ('linfl', '로그 물가')):
    for last, ln in ((None, '전체'), (pd.Timestamp('2025-07-31'), '2025-07까지')):
        for tr in (0, 1, 2):
            for L in (3, 6, 12):
                cf = f'{xn}, {ln}, 추세 {tr}차, 시차 {L}'
                rob('튀르키예 프리미엄', cf, ts('TRY', 'premium', tr, L, x, last)); rob('튀르키예 비중', cf, ts('TRY', 'share', tr, L, x, last)); rob('태국 비중', cf, ts('THB', 'share', tr, L, x, last))
        for L in (0, 6, 12):
            cf = f'{xn}, {ln}, 월 군집' + (f' + 시차 {L}' if L else '')
            rob('튀르키예·태국 고정효과', cf, panel(['TRY', 'THB'], L=L, x=x, last=last))
            if BR: rob('브라질 추가', cf, panel(['TRY', 'THB', 'BRL'], L=L, x=x, last=last))
        for L in (3, 6, 12): rob('튀르키예 − 태국', f'{xn}, {ln}, 시차 {L}', diff(L=L, x=x, last=last))
        if BR: rob('브라질 추가', f'{xn}, {ln}, 세 거래소가 모두 있는 달만', panel(['TRY', 'THB', 'BRL'], x=x, last=last, common=True))
        rob('튀르키예·태국 고정효과', f'{xn}, {ln}, 브라질이 있는 기간만(2023-03부터)', panel(['TRY', 'THB'], x=x, last=last, first=pd.Timestamp('2023-03-31')))
ROB = pd.DataFrame(ROB); ROB.to_csv(f'{OUT}/robustness.csv', index=False)
g = ROB.groupby('회귀', sort=False); print('설정에 따른 범위(전체 목록은 robustness.csv)')
print(pd.DataFrame({'설정 수': g.size(), '계수 최소': g.계수.min(), '계수 최대': g.계수.max(), 'p<0.05 비율': g.p.apply(lambda s: (s < .05).mean())}).round(3).to_string())
def verdict(r):
    if r.새_값 is None or pd.isna(r.새_값): return '계산 못 함'
    if round(r.새_값, int(r.자리)) == r.논문: s = '일치'
    elif np.sign(r.새_값) == np.sign(r.논문) and abs(r.새_값 - r.논문) <= max(.2 * abs(r.논문), 10.0 ** -r.자리): s = '비슷'
    else: s = '다름'
    if r.논문_p is not None and pd.notna(r.논문_p):
        sig = lambda p: .0005 < .05 if p == '<0.001' else float(p) < .05
        if sig(r.논문_p) != sig(r.새_p): s += ', 유의성 다름'
    return s
T = pd.DataFrame(CHK).drop_duplicates('항목', keep='last'); T['판정'] = T.apply(verdict, axis=1); T = T.drop(columns='자리')
print('\n논문 값과 비교'); print(T.to_string(index=False)); T.to_csv(f'{OUT}/check_vs_paper.csv', index=False)

# 8. 고정효과 결과가 기간, 나라별 추세, 차분에 얼마나 달라지는가
def fe(curs, first=None, trend=False, dif=0, L=0):
    q = M[M.currency.isin(curs)].sort_values(['currency', 'month']).copy()
    if dif: q[['share', 'infl']] = q.groupby('currency')[['share', 'infl']].diff(dif)
    q = q.dropna(subset=['share', 'infl']); q = q if first is None else q[q.month >= first]; q = q[q.groupby('month').currency.transform('size') > 1]
    X = [q[['infl']].values, pd.get_dummies(q.currency, drop_first=True, dtype=float).values, pd.get_dummies(q.month, dtype=float).values]
    if trend: X += [np.where(q.currency == c, (q.trend - q.trend.mean()) / 12, 0)[:, None] for c in curs[1:]]
    return ols(q.share, np.column_stack(X), L, q.month.values)
E = []
for lab, cs in (('튀르키예·태국', ['TRY', 'THB']), ('브라질 추가', ['TRY', 'THB', 'BRL'])):
    for conf, k in (('전체 기간', {}), ('2023-03부터', dict(first='2023-03-31')), ('전체 기간, 나라별 추세', dict(trend=True)), ('2023-03부터, 나라별 추세', dict(first='2023-03-31', trend=True)), ('1개월 차분', dict(dif=1)), ('12개월 차분', dict(dif=12))):
        a, b = fe(cs, **k), fe(cs, L=6, **k); E.append(dict(표본=lab, 설정=conf, 계수=a[0], p_월군집=a[2], p_시차6=b[2], N=a[3]))
E = pd.DataFrame(E); print('\n고정효과 결과의 민감도(p_월군집: 월 군집, p_시차6: 월 군집에 6개월 자기상관까지 허용)'); print(E.round(4).to_string(index=False)); E.to_csv(f'{OUT}/fe_sensitivity.csv', index=False)
