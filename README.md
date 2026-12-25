# 스테이블코인, 암호자산, 법정화폐 간 통화경쟁에 관한 연구: 분석 코드

서울과학기술대학교 일반대학원 경영학과 박사학위논문(함태웅)의 분석 코드입니다. 논문은 심사 전이라 이 저장소에 원고와 결과 파일을 넣지 않았습니다. 원자료도 출처마다 재배포 조건이 달라 넣지 않았고, 아래 표에 출처를 적었습니다.

## 실행

- `code/ch3`에서 `calibrate_g.py`를 뺀 네 개는 자료 없이 바로 돕니다.
- 나머지는 `data/`에 아래 표의 파일이 있어야 합니다. `code/notebooks`의 Colab 노트북이 원자료를 받아 옵니다.
- 표 5.2와 5.3에 쓰는 FRED 자료는 FRED API 키를 쓰거나 FRED에서 받은 CSV를 올려야 합니다. 키는 Colab 보안 비밀(`FRED_API_KEY`)에 넣습니다.

```
pip install -r requirements.txt
python code/ch3/calibrate_g.py          # 네트워크 세기 g 보정(약 10초)
python code/ch3/prop2_issuer_game.py    # 명제 2와 따름정리
python code/ch3/prop3_check.py          # 명제 3
python code/ch3/prop4_three_level.py    # 명제 1·4, 표 3.4
python code/ch3/numerical_example.py    # 표 3.3
python code/ch4/market_structure.py     # 시장구조, 표 4.1, 4.3, P3
python code/ch4/daily_regressions.py    # 제4장 일별 회귀 두 건
python code/ch4/exchange_wallets.py     # 표 4.4
python code/ch4/exchange_tron.py        # 제4장 제5절 9의 트론
python code/ch4/exchange_tron_terra.py  # 제4장 제5절 9의 트론(Terra 때)
python code/ch5/domestic_venues.py      # 제5장 국내 거래소와 P2P
python code/ch5/korea.py                # 표 5.2와 한국 예측 회귀
python code/ch5/trade_share.py          # 거래 비중
python code/ch5/interaction.py          # 표 5.7, 통제 기간의 프리미엄 수준과 기울기
python code/ch5/share_panel.py          # 표 5.3, 표 5.8
python code/ch5/cross_section_49.py     # 표 5.11
python code/ch5/nigeria_parallel.py     # 표 5.10의 나이지리아(2022–2023년)
python code/ch5/iran.py                 # 표 5.10의 이란
python code/check_tables.py             # 저장된 자료로 표 일곱 개를 재계산
python code/figures.py                  # 그림 4개(한글 글꼴 필요)
```

## 표·그림과 코드의 대응

| 논문 | 코드 |
|---|---|
| 명제 1·4, 표 3.4 | code/ch3/prop4_three_level.py |
| 보조정리 1, 명제 2, 따름정리 | code/ch3/prop2_issuer_game.py |
| 명제 3 | code/ch3/prop3_check.py |
| 표 3.3 | code/ch3/numerical_example.py |
| 제3장 제5절 g 보정 | code/ch3/calibrate_g.py |
| 제3장 제5절 체인별 패널 | 제4장_재확인_Colab.ipynb |
| 제4장 제5절 3·6의 일별 회귀 | code/ch4/daily_regressions.py |
| 시장구조, 표 4.1 전체 변화·재흡수율, 4.3, P3 | code/ch4/market_structure.py |
| 표 4.4 | code/ch4/exchange_wallets.py(자료 수집은 제5장_남은과제_Colab.ipynb) |
| 제4장 제5절 9의 트론 | code/ch4/exchange_tron.py(자료 수집은 제4장_트론거래소_Colab.ipynb) |
| 제4장 제5절 9의 트론(Terra 때) | code/ch4/exchange_tron_terra.py(자료 수집은 제4장_트론_Terra_Colab.ipynb) |
| 표 4.2 | 제5장_재추정_Colab.ipynb |
| 제4장 온체인·무작위화·시간별 회귀 | 제4장_재확인_Colab.ipynb |
| 표 5.1, 5.5–5.7, 5.9, 5.10 | 제5장_재추정_Colab.ipynb |
| 제5장 원화 월별, 국지투영, 국가별 기울기, blue 대비 전후, 제4장 모멘텀 | code/check_tables.py |
| 표 5.9 거래 비중, 통제 기간 비중 차이, USDT·USDC 시세 차이 | code/ch5/trade_share.py |
| 표 5.7, 통제 기간의 프리미엄 수준(월 고정효과 포함), 국가별 기울기 재계산 | code/ch5/interaction.py |
| 표 5.3, 5.8 | code/ch5/share_panel.py(자료 수집은 제5장_물가자료_Colab.ipynb) |
| 표 5.2, 제5장 제5절 3 한국 예측 회귀 | code/ch5/korea.py |
| 제5장 제5절 11 국내 거래소·P2P | code/ch5/domestic_venues.py |
| 표 5.10의 나이지리아(188일) | code/ch5/nigeria_parallel.py |
| 표 5.10의 이란(864일) | code/ch5/iran.py |
| 표 5.11 | code/ch5/cross_section_49.py(자료 수집은 제5장_남은과제_Colab.ipynb) |
| 표 4.1, 4.2, 5.1, 5.4–5.6, 5.10 재계산 | code/check_tables.py |
| 그림 4.1, 4.2, 5.1, 5.2 | code/figures.py |

## 필요한 자료와 출처

| 파일 | 내용 | 출처 |
|---|---|---|
| data/ch4/supply_5coins.csv | USDT, USDC 등 5개 코인의 일별 유통량(수량과 달러 가치) | DefiLlama |
| data/ch4/usdt_by_chain.csv.gz, usdc_by_chain.csv.gz | 체인별 일별 유통량 | DefiLlama |
| data/ch4/mint_burn_logs.csv.gz | USDC의 발행·소각 기록 | Etherscan |
| data/ch4/exchange/ | 이더리움 거래소 지갑 248개의 목록과 일별 USDT·USDC 잔고, 총발행량(115일) | 이더리움 온체인, 주소 라벨은 github.com/brianleect/etherscan-labels(2023년 10월 판) |
| data/ch4/exchange/tron_exchange_usdt.csv, tron_usdt_total.csv | 거래소 8곳의 트론 USDT 보유분과 트론의 USDT 유통량(2022-11~2023-12) | DefiLlama |
| data/ch4/exchange/tron_flows_*.csv, tron_wallets.csv | 트론 거래소 지갑과 크게 움직인 주소의 일별 USDT 순변화(2022년 5월, 2023년 3월)와 지갑 목록 | Google BigQuery 트론 공개 자료, 지갑은 Dune Spellbook과 DefiLlama 어댑터 |
| data/ch4/hourly.csv.gz, svb_15min.csv | 시간별·15분별 시세와 순매도 | 바이낸스, Bitstamp |
| data/ch5/parallel_*.csv | 현지 USDT 시세, 공식·병행환율 | 바이낸스, 블루리틱스 등(노트북에 표시) |
| data/ch5/daily_*.csv, panel_*.csv | 현지 USDT 프리미엄 일별·월별 패널 | 제5장_재추정 노트북이 만든 자료 |
| data/ch5/cpi_*.csv | 월별 물가 | 세계은행, INDEC, IMF, FRED |
| data/ch5/chinn_ito.csv | 자본개방도 지수 | Chinn–Ito |
| data/ch4/stablecoin_supply_16.csv | 스테이블코인 16종과 달러 연동 전체의 일별 유통량 | DefiLlama |
| data/ch5/volume/ | 16개 시장의 USDT·BTC·USDC 일별 시세와 거래량 | 바이낸스, Indodax, 업비트, 빗썸, 코인베이스 |
| data/ch5/prices/ | 14개국 월별 물가, FRED의 OECD 물가 8개국, GDP, 유로·파운드 환율 | 세계은행, INDEC, IMF(DBnomics), FRED, ECB |
| data/ch5/nairametrics_daily.csv | 나이지리아 병행환율 일별 보도값(2022-06-07~2023-06-22, 193일)과 기사에 적힌 전 거래일 값 | Nairametrics의 2022년·2023년 누적 기사 |
| data/ch5/iran_daily.csv | 이란 USDT 시세(Wallex)와 자유시장 달러 환율(Bonbast, TGJU), 리알 | github.com/k1monfared/exchange_rate, github.com/kooroshkz/Dollar-Rial-Toman-Live-Price-Dataset |
| data/ch5/cross/ | 통화별 USDT P2P 프리미엄(2026년 11–12월), 자본개방 지수, 물가 | usdt-premium-index(CC BY 4.0), Chinn–Ito, 세계은행 |
| data/ch5/korea/ | 비트코인 달러 가격, 원/달러 환율, 업비트 일봉 3종 | FRED(CBBTCUSD, DEXKOUS), 업비트 |
| data/ch5/domestic/ | 국내 거래소 3곳의 일별 시세·거래량, 공식환율, 물가, 바이낸스 현물 시세 | BtcTurk, Mercado Bitcoin, Bitkub, ECB, 야후, 블루리틱스, 세계은행, 바이낸스 |
| data/base/ | 유통량·시장 일별 자료와 공시 사건 목록 | 저자의 GitHub 저장소 beingham/stablecoin |

자료를 새로 받아 돌리면 날짜가 늘어나 표본 수와 계수가 조금 달라질 수 있습니다.

## 관련 논문

Ham, T.-W., & Chun, S.-H. (2027). Do reserve disclosures move stablecoin markets? Event-study evidence from USDT and USDC. *FinTech, 6*(1), 1. https://doi.org/10.3390/fintech0004675558 (재현 자료: https://github.com/beingham/stablecoin)
