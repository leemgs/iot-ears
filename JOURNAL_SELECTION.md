# SCI(E) 저널 선정 — IEEE Sensors Journal

작성일: 2026-12-18 · 대상 원고: `paper/main.tex` (6쪽, `paper/main.pdf`)
대상 연구: `leemgs/iot-ears` — STM32L475 IoT 노드에서의 3-클래스 음향 장면 분류(ASC) 파이프라인
및 그 자원 예산·평가 프로토콜 감사

---

## 1. 결론

**IEEE Sensors Journal (ISSN 1530-437X, e-ISSN 1558-1748)** 을 투고 저널로 선정한다.

선정 근거를 한 줄로 요약하면, 이 연구는 "센서 노드에서 취득한 신호를 어떻게 처리·분류하고,
그 처리기가 실제 하드웨어에서 얼마를 쓰며, 그 수치를 어떻게 재현하는가"를 다루는
**센서 시스템 논문**이며, IEEE Sensors Journal의 공식 Topics of Interest 중
*Sensor Systems: Signals, Processing, and Interfaces* 와
*Sensor Data Processing (…processing of wave e.g. electromagnetic and acoustic…,
detection, estimation and classification based on sensor data)* 에 정확히 해당한다.

- 저널 공식 소개: “peer-reviewed, semi-monthly online journal devoted to sensors and sensing phenomena”
  <https://ieee-sensors.org/ieee-sensors-journal/>
- 공식 지표(같은 페이지): Impact Factor 4.5, Acceptance Rate 25 %,
  Submission-to-ePublication 중앙값 8.8주 → 심사·게재 지연 위험이 상대적으로 낮다.

## 2. 게재비 0원 · 무료 페이지 상한 (공식 페이지 근거)

공식 출처: IEEE Sensors Council, *Guide for Authors* — <https://ieee-sensors.org/ieee-sensors-journal/for-authors/>
보조 출처: IEEE Author Center, *2026 IEEE Publications APC List* (JSEN 행) —
<http://magazines.ieeeauthorcenter.ieee.org/wp-content/uploads/sites/10/IEEE-Article-Processing-Charges-List.pdf>

| 항목 | 공식 문구 / 값 | 우리 원고 |
|---|---|---|
| 게재 방식 | Hybrid (구독 경로 + 선택적 OA). APC 목록표의 JSEN 행: `Hybrid` | 구독(비OA) 경로 선택 |
| 무료 페이지 상한 | “Normally, the length of a submitted manuscript should not exceed **8 pages** formatted in double-columns.” | **6쪽** → 상한 이내, 초과 없음 |
| 초과 페이지 요금 | “**$175 per page** in excess of the first eight published pages … These charges are **mandatory**” | 해당 없음 (0원) |
| 비OA 출판 비용 | “Even in case of publication **not in OA**, the author(s) … will be asked … to pay a **voluntary** fee of **$110 per page**” | *voluntary(임의)* 이므로 납부 거절 → **0원** |
| OA(선택) | “open access (OA) publishing with a fee of **US$2,800**” | 선택하지 않음 |
| 투고료·컬러료 | 공식 가이드에 별도 언급 없음(컬러는 온라인 무료, 인쇄 컬러는 별도 안내) | 온라인 판만 사용 |

**결론: 8쪽 이내 · 비OA 경로 · voluntary $110/page 미납 시 게재비 0원.**
(주의: 9쪽부터는 페이지당 $175가 *mandatory* 이므로, 리비전에서 8쪽을 넘기면 즉시 유료가 된다.
현재 6쪽이며 리비전 여유는 2쪽이다. `tools/check_paper.py --free-pages 8` 로 자동 검사한다.)

## 3. 왜 이 저널인가 — 스코프·독자층·학술적 기여

1. **스코프 일치.** JSEN의 Topics of Interest에는 *Acoustic and Ultrasonic Sensors*,
   *Sensor Networks*, *Sensor Systems: Signals, Processing, and Interfaces*,
   *Sensor Applications*, *Sensors in Industrial Practice* 가 포함된다. 본 원고는 마이크 1개로
   실내/실외/차량 내를 판별하는 상시 동작 센서 노드의 신호처리·분류·배포를 다루므로 정확히 이 범주다.
2. **독자층이 필요로 하는 형태의 결과.** JSEN 독자는 “정확도 표”보다 **플래시·RAM·연산량·재현 절차**를
   먼저 본다. 본 원고는 X-CUBE-AI 4.1.0 벤더 리포트로 측정한 30.09 KiB ROM / 17.00 KiB RAM(+3.76 KiB I/O)
   / 517,361 MACC per frame(= 16.2 M MACC/s) 을 제시하고, 프레임 단위가 아닌 **초당 연산률**로 환산해
   대상 부품의 클록·소비전류와 직접 비교 가능한 형태로 준다(Table I).
3. **분야를 전진시키는 지점.** 이 논문의 결론은 “더 작은 모델”이 아니라
   **“내보낸 표준화 상수(960개 mean/std)는 학습 잔재가 아니라 배포 파라미터”** 라는 측정된 명제다.
   가중치를 고정한 채 상수만 현장 데이터(클래스당 라벨 없는 30초 1개)로 재보정하면
   프레임 정확도 0.630 → 0.889, 클립 정확도 6/9 → 6/6 으로 회복된다(Table II, Fig. 5).
   선형 대조군이 동일 특징에서 0.968 을 내므로 병목은 표현이 아니라 내보낸 상수와 학습 데이터량이다.
   센서 시스템 독자에게는 **설치 현장에서 3분 안에 실행 가능한 절차**로 바로 옮길 수 있는 결과다.
4. **재현성이라는 저널 가치.** JSEN은 “Sensor Phenomenology, Modelling, and **Evaluation**” 을
   주제로 명시한다. 본 원고는 TensorFlow 1.14 없이 아티팩트를 검증하는 NumPy 재구현 도구,
   단위 테스트, 레이아웃·참고문헌 자동 점검 스크립트를 함께 공개해 평가 자체를 재현 가능하게 만든다.
5. **원고 형식 적합성.** 6쪽(8쪽 상한), 초록 246단어, 색인어 9개, IEEE 번호식 참고문헌 27편 —
   저널의 정량 규약 안에 들어온다. 단일 익명(single-anonymous) 심사이므로 별도 익명화가 필요 없다.

## 4. 검토했으나 탈락시킨 후보와 근거

| 후보 | 게재비 | 판정 | 근거·사유 |
|---|---|---|---|
| ACM 계열 (TECS, TOSN, CSUR 등) | 유료 | 제외 | 2026-01-01 전면 OA 전환 → 구독 경로 소멸, APC 필수 |
| IEEE Access | 유료 | 제외 | 전면 OA 저널, 비OA 경로 없음 |
| MDPI Sensors / Electronics / Applied Sciences | 유료 | 제외 | 전면 OA, APC 의무 |
| **Microprocessors and Microsystems** (Elsevier, ISSN 0141-9331) | 0원(구독 경로) | 제외 — 스코프 불일치 | 공식 Aims & Scope: “**While software is not in the main focus of this journal**”, 하드웨어 중심. 우리 기여(파이프라인·프로토콜 감사)는 소프트웨어/평가 중심이라 부적합. <https://www.sciencedirect.com/journal/microprocessors-and-microsystems/publish/guide-for-authors> |
| **KSII TIIS** (SCIE) | 유료 | 제외 | 공식 Author Guide: “publication fee is USD 1000 for the papers submitted after January 1, 2027”, 그 이전 $700. 0원 불가. <https://itiis.org/author-guide> |
| **ETRI Journal** (SCIE, diamond OA) | 0원 | **대안(2순위)** | APC·페이지 차지 없음, 8–10쪽 규약. 단 전면 OA이며 통신·전자 중심이라 본 원고의 센서 시스템 서사에는 JSEN이 더 맞음. 무료 페이지 규약은 KCI 기관정보 및 Wiley 안내 기준이며, 투고 전 Wiley 저자 가이드에서 재확인 필요. |

## 5. 투고 규약 준수 체크리스트 (자동 검사 결과 포함)

`python3 tools/check_paper.py paper/main.pdf --log paper/build.log` 실행 결과 (2026-12-18):

```
PDF: paper/main.pdf   pages=6 (free allowance 8)
layout: 0 margin violation(s), 5 full-width span(s) on page(s) [1, 5]
log: overfull=0 undefined=0 underfull=8
text: abstract=250 words, keywords=9, references=27
[PASS] pages_within_free_allowance   [PASS] no_margin_violations
[PASS] no_overfull_hbox              [PASS] no_undefined_references
[PASS] abstract_word_count           [PASS] min_keywords
[PASS] references_present            [PASS] all_bib_entries_identified
[PASS] statements_present
RESULT: PASS
```

| 규약 | 요구 | 현재 | 상태 |
|---|---|---|---|
| 전체 페이지 | ≤ 8 (초과 시 $175/쪽) | 6 | OK |
| 초록 | 통상 150–250 단어(간결·사실) | 250 | OK |
| 색인어 | 최소 5개 | 9 | OK |
| 그림 초록 | **필수**(“now a graphical is mandatory”) | `paper/figures/graphical_abstract.png` (1600×800) | OK |
| 본문 구조 | 서론–방법–결과–고찰–결론 + Statements | 포함 | OK |
| 참고문헌 | 번호식(IEEE), 본문 인용과 1:1 | 27편, 미인용 0·미등재 0 | OK |
| Funding/COI/Data/AI 고지 | 저널·IEEE 정책상 필요 | Statements 절에 4종 모두 | OK |
| 익명성 | single-anonymous (익명화 불필요) | 저자·소속 표기 | OK |

참고문헌 실존·메타데이터 검증: `python3 tools/verify_references.py` →
27편 전수 대조(Crossref DOI 22편, arXiv 7편, 웹 4편 — DOI 보유 항목은 DOI로, arXiv 항목은 arXiv API로,
웹 항목은 HTTP 응답으로 확인), **불일치 0건, 미인용 0건, 미등재 0건**.

## 6. Desk Reject 위험과 대응

| 위험 | 징후 | 대응 |
|---|---|---|
| “응용 사례 연구로 신규성 부족” | 3클래스·소형 CNN | 기여를 모델이 아니라 **배포 예산 측정 + 프로토콜 감사 + 상수 재보정 절차**로 명시(§I C1–C5, §VI) |
| “평가 데이터 규모 부족” | 9개 평가 클립 | 프레임/클립 두 수치를 모두 보고하고, 비중첩 프레임(P3)으로 재확인. 한계를 §VI-D “Threats to validity”에 명시 |
| “양자화 후 정확도 미보고” | INT8 그래프 | **P0**: INT8 TFLite vs float 동일 프레임 비교 표 추가 (REVIEWER_ACCEPT_TODO.md) |
| “온디바이스 지연·에너지 없음” | MACC만 제시 | **P0**: 보드 실측 지연·소비전류 1회 측정 |
| “84프레임 혼동행렬 재현 불가” | 학습 스크립트와 불일치 | 원고에 불일치 사실을 그대로 기재하고 P0로 재생성 요구 |

## 7. 참고 링크

- JSEN 저널 소개·Topics of Interest: <https://ieee-sensors.org/ieee-sensors-journal/>
- JSEN Guide for Authors(페이지·요금): <https://ieee-sensors.org/ieee-sensors-journal/for-authors/>
- IEEE 2026 APC 목록(JSEN 행: Hybrid, $2,800 OA, $175/쪽 초과): <http://magazines.ieeeauthorcenter.ieee.org/wp-content/uploads/sites/10/IEEE-Article-Processing-Charges-List.pdf>
- 투고 포털: <https://ieee.atyponrex.com/journal/sensors>
