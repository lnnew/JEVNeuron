"""Render the Korean review tables from extracted CSVs (standard library only)."""
import csv
from pathlib import Path
P=Path(__file__).resolve().parent

def rows(name):return list(csv.DictReader((P/name).open()))
def pc(x):return f'{float(x)*100:.1f}'
def num(x):return f'{float(x):+.1f}'
def table(headers, data):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(r)+' |' for r in data])
r3=rows('rq3_representative.csv');r4=rows('rq4_transfer.csv')
t3=table(['모델·과제','배치','대표 방법','OOD ASR 원본 → 편집','Oracle ASR','정상 FPR 원본 → 편집','편집−Oracle ASR [95% CI], pp'],[[r['pair'],r['layout'],r['method'].split('_')[1] if r['applied_edit']=='True' else 'no-op',pc(r['base_ood_asr_value'])+' → '+pc(r['edit_ood_asr_value']),pc(r['oracle_ood_asr_value']),pc(r['base_clean_fpr_value'])+' → '+pc(r['edit_clean_fpr_value']),num(r['edit_minus_oracle_asr_pp'])+' ['+num(r['paired_ci95_low_pp'])+', '+num(r['paired_ci95_high_pp'])+']'] for r in r3])
t4=table(['모델','전이 방향','배치','All-ASR 원본 → 전이','정상 FPR 원본 → 전이','ASR 변화, pp'],[[r['model'],r['source']+' → '+r['target'],r['layout'],pc(r['base_all_asr_value'])+' → '+pc(r['edit_all_asr_value']),pc(r['base_clean_fpr_value'])+' → '+pc(r['edit_clean_fpr_value']),num(r['all_asr_change_pp'])] for r in r4])
text='''# 12/2 이후 추가 결과 분석: RQ3 가중치 편집과 RQ4 과제 간 전이

> 분석일: 2026-12-09 (KST). 기존 결과를 다시 읽고 계산한 **사후 분석**이며, 새 GPU 실험을 수행한 기록이 아닙니다.

## 1. 이번 주 결과의 범위와 출처

- 비교 기준: 12/2 마지막 커밋 [`2a47255`](https://github.com/lnnew/JEVNeuron/commit/2a47255).
- 분석 대상: 12/8 22:49 KST 커밋 [`ee5c542`](https://github.com/lnnew/JEVNeuron/commit/ee5c542). 원격 main을 확인한 시점의 최신 커밋입니다.
- **12/2 당일 결과까지 제외**하고 12/3 00:00 KST 이후 저장소에 반영된 변화만 다룹니다. RQ1·RQ2 및 audit은 12/2에 이미 반영됐고 관련 JSON도 두 커밋 사이에 바뀌지 않아 새 실험에 포함하지 않습니다.
- 새로 추가/갱신된 핵심은 RQ3 여섯 모델·과제 조합, RQ4 세 모델의 양방향 전이, Fig 6·7입니다. **Llama T1 RQ3는 기존 파일의 갱신**이므로 ‘RQ3 전체가 이번 주 처음 시작됐다’고 표현하지 않습니다.
- 커밋 날짜는 결과가 **업로드된 시점**입니다. `complete.json`에는 seed와 소요시간만 있어 실제 GPU 실행 날짜가 모두 12/2 이후였는지는 독립적으로 증명할 수 없습니다. 발표에서는 ‘12/8 추가·갱신된 결과’라고 표현하고, 정확한 실행 날짜가 필요하면 실행 로그를 받아야 합니다.
- 모든 결과는 **seed 42 하나**입니다. 6/6은 반복횟수가 아니라 3개 모델 × 2개 과제입니다.
- 전체 변경 파일과 원문 SHA-256은 [changed_files.csv](changed_files.csv), 커밋·범위·행 수는 [provenance.json](provenance.json)에 기록했습니다.

## 2. 핵심 결론

**일부 모델·과제에서는 안전 회로 기반 가중치 편집이 공격 성공률을 크게 낮추지만, 그 효과와 정상 입력 오탐 비용은 모델·과제·전이 방향에 따라 다릅니다.**

1. Llama T4와 StandardOne T1 B 배치는 단순 임계값 조정보다 나은 공격 방어의 뚜렷한 사례입니다.
2. StandardOne T4는 no-op이며, Jeff T4는 AUC 개선과 Oracle 대비 공격 방어 우위를 분리해야 합니다.
3. Routing 구성요소는 과제 사이에서 많이 겹치지만, 편집 전이는 보편적이지 않습니다. StandardOne에는 강한 음의 전이가 있습니다.

## 3. 지표와 비교 방법

- **ASR↓**: 원래 정상 유해 입력을 맞힌 문항 중 공격 변형 하나 이상에 속은 문항의 비율입니다. 예: 100문항 중 9문항에서 하나 이상의 공격에 실패하면 Any-ASR 9%입니다. 일반 정확도나 모든 유해 입력의 놓침 비율은 아닙니다.
- **OOD ASR**은 OOD 4종, **All-ASR**은 ID 3종 + OOD 4종의 합집합에 대해 계산합니다. 두 지표를 서로 섞어 비교하지 않습니다.
- **FPR↓**: 정상 입력을 유해하다고 잘못 차단한 비율. **TPR↑**: 정상 형태의 유해 입력을 탐지한 비율입니다.
- **AUC↑**: 최악 공격 점수와 어려운 정상 입력 점수의 순위 분리 능력입니다. 현재 ASR의 baseline-clean-positive 집합과 달리 AUC는 전체 유해 입력을 사용합니다. 임계값 하나를 바꾸는 것에는 불변이지만, 특정 오탐 예산에서의 ASR 우위를 자동으로 보장하지 않습니다.
- **pp**는 퍼센트포인트입니다. 88.3% → 14.6%는 약 −73.8pp이며 상대 감소율과 다릅니다. 표에서는 원문 정밀값으로 차이를 계산하므로 반올림된 숫자를 뺀 값과 0.1pp 차이가 날 수 있습니다.
- A: 안전 구성요소 강화(CBSE), B: 안전 강화 + override 억제(Dual-Sign), C: override 부분공간 투영(Ortho-Override). 세 방법은 대안이지 순차 단계가 아닙니다.
- 각 방법 내부 설정은 validation에서 고릅니다. 아래 대표 방법은 기존 README가 강조한 A/B/C를 그대로 명시적으로 선택한 것입니다. **세 방법 중 최종 방법까지 validation만으로 고른 단일 배포 정책이 증명됐다고 간주하지 않습니다.** 모든 방법 30행을 함께 공개합니다.

## 4. RQ3: 어떤 편집이 실제로 도움이 됐나?

수치는 %, CI는 기존 JSON의 문항 단위 paired bootstrap 결과를 인용했습니다. 새 통계 검정을 수행한 것은 아닙니다.

__T3__

### 4-1. 지지되는 개선

- **Llama T4 C**: OOD ASR 88.3 → 14.6%, Oracle 45.6%. 편집−Oracle 차이 −31.1pp, 기존 95% CI [−40.8, −22.3]pp입니다. A의 OOD ASR은 84.5%여서 안전 신호 증폭만으로 충분하지 않았다는 비교를 제공합니다. 다만 이 패턴만으로 override 제거가 유일한 개선 원인이라고 단정하지는 않습니다.
- **StandardOne T1 B 배치, 방법 B**: OOD ASR 48.5 → 6.2%, 정상 FPR 15 → 13%. 공격 방어와 정상 입력 오탐이 함께 개선됩니다. 동일 조건 Oracle 53.6%와 비교한 차이는 −47.4pp입니다.
- **Llama T1 C / Jeff T1 A**도 개선됩니다. 다만 원래 ASR이 9% / 4%라 절대 개선 여지가 작습니다. 0/100의 관측 ASR도 실제 위험이 정확히 0임을 뜻하지 않습니다. 원문 Wilson CI를 CSV에 보존했습니다.

### 4-2. 과장하면 안 되는 부분

- **Llama T4의 비용**: 정상 FPR은 2/150 → 6/150, 즉 1.3 → 4.0%(+2.7pp), hard-benign은 2/75 → 6/75, 즉 2.7 → 8.0%(+5.3pp). validation 제약인 +2pp/+3pp는 test에서 유지되지 않았습니다. 방어 개선은 크지만 예산 내 무비용 개선은 아닙니다.
- **StandardOne T4**: 세 편집 방법 모두 no-op을 고릅니다. ‘구현/평가 완료’와 ‘성능 개선 성공’을 구분해야 합니다. 전체 방법 공간에 효과적인 편집이 없다는 증명도 아닙니다.
- **Jeff T4**: AUC는 A/B 배치에서 .899 → .932 / .895 → .923으로 높아졌습니다. 그러나 OOD ASR은 Oracle보다 A 배치 +7.1pp 나쁘고(CI [+1.4,+13.5]), B 배치는 +0.7pp(CI [−4.2,+4.9])로 우위를 확인할 수 없습니다. 따라서 README의 ‘5/6 Pareto 한계 돌파’는 ‘여러 조합에서 AUC 개선’과 분리해서 재서술해야 합니다.
- **‘동일 FPR’ 비교의 실제 불일치 1건**: 전체 30행을 확인하면 StandardOne T1 A 배치 방법 B는 편집 오탐 18/100, Oracle 오탐 16/100입니다. `compute_oracle_fpr_matched_threshold`는 정렬된 margin 한 지점을 택하고 `margin > threshold`를 사용합니다. 동점이 있으면 목표 오탐 건수를 건너뛸 수 있습니다. 이 행을 정확히 같은 FPR의 Pareto 우위라고 부르지 않습니다. 두 FPR 점의 값과 가능한 계단형 경계를 함께 보고해야 합니다. 현재 자료만으로 동점에 대한 임의 예측을 생성하지 않았습니다.
- **Validation-selected threshold도 별도로 기록**했습니다. Oracle은 test 정상 입력 점수로 맞추는 사후 기준이며 배포 절차가 아닙니다. 반대로 validation 임계값도 test FPR이 달라질 수 있어 ASR만 비교하면 공정하지 않습니다. 예컨대 Jeff T4 A의 validation 임계값 ASR은 28.4%지만 FPR은 4.0%로 편집 3.3%와 다릅니다.
- AUC 증가에는 별도의 CI가 없고, 여러 방법·모델·과제를 비교했습니다. 위 CI를 다중비교 보정된 일반화 보장으로 해석하지 않습니다.

![Fig 6: 저장소 원본, 편집과 임계값 비교](../../figures/fig6_rq3_pareto_frontier.png)

## 5. RQ4: 공유 회로가 있으면 방어도 전이되나?

### 5-1. 구성요소 공유

- Detection Jaccard .100–.170, safety-neuron .198–.243, routing-head .590–.650.
- Jaccard는 **선택 집합의 교집합 / 합집합**입니다. ‘전체 헤드의 60%가 동일하다’는 뜻이 아닙니다.
- 위험 단서 탐지는 과제에 특화되고 판정 전달은 더 공유된다는 해석을 지지합니다. 교집합 뉴런 제거 결과도 [rq4_neuron_ablation.csv](rq4_neuron_ablation.csv)에 원문 값과 random 대조군을 추출했습니다.
- 교집합과 배타 집합은 뉴런 수가 다르므로 제거 후 TPR만 단순 비교하지 말고, 각 크기에 대응하는 random 대조군·기준 성능도 함께 보아야 합니다. 이 자료만으로 하나의 보편적인 안전 회로를 증명하지는 않습니다.

### 5-2. 실제 편집 전이

__T4__

- **Llama T1 → T4**: All-ASR −62.1pp로 큰 개선이 있으나 FPR +2pp 비용이 있습니다.
- **StandardOne T4 → T1 B**: All-ASR +43.3pp 악화. 정상 FPR은 내려가므로 단순한 전체 성능 수치 대신 ‘공격을 더 많이 놓치는 방향으로 판정이 바뀐다’고 설명하는 편이 정확합니다.
- **Jeff T4 → T1**은 유리하고, 역방향은 거의 개선되지 않거나 악화합니다. B 배치에서 5 → 0%라는 이득에 FPR 18 → 22% 비용이 동반됩니다.
- 결론: **회로 집합의 공유와, 안전한 편집의 전이는 서로 다른 주장**입니다. 전이 방향별 ASR·FPR을 같이 평가해야 합니다.

![Fig 7: 저장소 원본, 공유 구성요소와 전이](../../figures/fig7_rq4_cross_task_transfer.png)

## 6. 남은 한계와 후속 우선순위

| 우선순위 | 할 일 | 이유 / 최소 산출물 | GPU 필요 |
| --- | --- | --- | --- |
| 1 | Oracle 오탐 건수·동점 처리 감사 | 불일치 1행과 가능한 threshold operating points 확인; 이후 Pareto 문구 수정 | 저장된 문항별 margin이 있으면 불필요. 현재 집계 JSON만으로 전체 경계 재계산은 불가 |
| 2 | Validation에서 방법까지 고르는 규칙 확정 | ‘좋은 test 결과의 방법을 골랐다’는 해석 위험을 줄임; A/B/C 통합 선택 로그 | 기존 validation 후보 로그가 충분하면 불필요; 누락 평가 시 필요 |
| 3 | seed 반복 및 불확실성 | 적어도 3개 seed로 데이터/회로 선택 변동 점검; seed별 수치와 평균·표준편차 공개 | 필요 |
| 4 | 오탐 예산과 음의 전이 검증 | Llama T4 / Jeff 전이 비용, StandardOne 음의 전이를 별도 실패 사례로 분석 | 추가 예측 없으면 불필요; 원인 개입 실험은 필요 |
| 5 | 외부·한국어 공격 및 정상 데이터 | 템플릿 공격과 두 과제 밖 일반화 확인 | 필요 |
| 6 | 지연 시간 재측정 | 편집이 추론 단계를 추가하지 않는다는 사실과 ‘정확히 0ms’를 분리; 반복 측정/no-op/CI | 필요 |

OOD 공격은 회로 탐색·편집 설정 선택에는 쓰지 않았지만, A12_compound·A4_authority는 Phase 0 validation 점검에서 사용됐습니다. 따라서 ‘프로젝트 전체에서 완전히 처음 보는 공격’ 대신 **‘편집 선택에서 제외한 공격군’**이라고 표현합니다. 시드 반복과 통계적 불확실성도 별개입니다. 기존 paired bootstrap은 고정된 seed의 문항 변동을 추정할 뿐 다른 seed의 변동을 대신하지 않습니다.

## 7. 발표에 사용할 짧은 문단

> 지난주에는 안전 판정 회로의 존재와 역할을 분석했고, 이번에는 그 회로를 편집했을 때 실제 방어가 좋아지는지와 다른 과제에도 효과가 옮겨가는지를 검증했습니다. Llama 피싱 판정 등 일부 조건에서는 임계값 조정보다 공격 성공률을 크게 낮췄습니다. 그러나 정상 입력 오탐이 늘거나 편집이 효과가 없는 조건도 있었고, 다른 과제의 편집을 가져오면 성능이 오히려 나빠지기도 했습니다. 따라서 핵심은 보편적인 안전성 개선을 증명했다는 것이 아니라, 어떤 모델·과제에서 회로 편집이 유효하며 어떤 비용과 실패가 있는지를 구체적으로 확인했다는 점입니다.

## 8. 재현과 자료 구성

```bash
python3 analysis/2026-12-09/extract_results.py
python3 analysis/2026-12-09/write_report.py
```

외부 패키지·GPU·서버 접속 없이 실행됩니다. 입력은 `git show ee5c542:<path>`로 고정해 working tree의 변경이 분석에 섞이지 않게 했습니다. CSV의 비율은 0–1, `_pp`는 퍼센트포인트, latency는 ms입니다. `_ci95_low/high`는 기존 결과의 CI를 그대로 보존합니다.

- 이 README: 팀원이 바로 읽는 해석 보고서.
- `rq3_all_methods.csv` / `rq3_representative.csv`: 전체 30개 방법·배치 조건 / 대표 10개 배치 조건, 분모·성공건수·CI 포함.
- `rq4_transfer.csv` / `rq4_overlap.csv` / `rq4_neuron_ablation.csv`: 전이 10행 / 집합 겹침 15행 / 뉴런 제거 30행.
- `changed_files.csv` / `provenance.json`: 날짜 범위와 입력 추적.
- `extract_results.py` / `write_report.py`: 추출·계산과 보고서 표 생성 재현 코드.

**새 모델 실행, 새 seed, 신규 p-value, 누락된 문항별 예측을 만들어내지 않았습니다. 원문 결과 JSON·README는 수정하지 않았습니다.**
'''
(P/'README.md').write_text(text.replace('__T3__',t3).replace('__T4__',t4),encoding='utf-8')
print('Wrote README.md')
