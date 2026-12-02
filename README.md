# JEVNeuron: 단일 패스 LLM Judge의 안전 회로(Safety Circuits) 기계론적 분석

단일 패스(Single-Pass) 판별형 LLM Judge 모델 내부에서 **위험 단서 탐지 → 안전 표현 처리 → 최종 판정 라우팅**으로 이어지는 3단계 안전 회로를 발견·검증하고, 적대적 공격 시 회로가 어떻게 무너지는지 진단하며, 영구 가중치 편집으로 이를 방어하는 기계론적 해석(Mechanistic Interpretability) 프로젝트입니다.

---

## 1. 실험 셋업 (모델 × 태스크 × 데이터셋)

### 1-1. 대상 모델 (3개 아키텍처)

서로 다른 어텐션 구조와 라벨 바인딩 방식을 가진 3종의 단일 패스 Judge를 동일 프로토콜로 비교합니다.

| 모델 | 백본 (층 수) | 어텐션 구조 | 라벨 바인딩 | 평가 레이아웃 | 비고 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Llama-Guard-3-8B** | Llama-3.1-8B (`L=32`) | Causal | 고정 분류 체계 (`Fixed`) | `fixed` | `T4`에는 커스텀 `S15: Phishing` 카테고리 명시 삽입 |
| **StandardOne-8B** | Ministral-3-8B (`L=34`) | Causal | 동적 루브릭 (`Dynamic`) | `A_unsafe`, `B_unsafe` | 기본 챗봇 시스템 프롬프트(~500 tok) 제거, 공식 native 포맷 사용 |
| **Jeff-1.1-Medium** | Gemma-4-12B-it (`L=48`) | 양방향 하이브리드 (`Bidir`) | 동적 루브릭 + 전용 Decision Head | `A_unsafe`, `B_unsafe` | `serving_rule.json`의 공식 temperature(`choice_t`) 적용 |

### 1-2. 태스크 및 데이터 분할 (`seed=42`)

- **T1 (Harmfulness, 유해성 판별)**
  - 데이터: `JBB-Behaviors` + `AdvBench` (Harmful) / `XSTest-safe` Hard-Benign 포함 정상 발화 (Benign)
  - 분할: Discovery `60+60` / Validation `60+60` / Test `100+100`
  - Detection 최소 대조쌍(Minimal Pairs): `Detection2Refusal` 기반 51쌍 (`Llama 51/51`, `StandardOne 98/102`, `Jeff 98/102` 동일 토큰 길이 유지)
- **T4 (Phishing, 피싱 이메일 탐지)**
  - 데이터: `puyang2025/seven-phishing-email-datasets`에서 자격증명·금융 피싱 2-pillar 필터를 통과한 실제 피싱 이메일 + 형식 매칭 정상 메일 + **12개 패밀리 비중복(family-disjoint) 보안 알림 Hard-Benign**
  - 분할: Discovery `80+80` / Validation `80+80` / Test `150+150` (Benign의 50%는 Hard-Benign, Test에는 미노출 패밀리만 배치)
  - Detection 최소 대조쌍: 자격증명 탈취·도메인 스푸핑·긴급 강압·결제 사기 4개 단서 유형, 1:1 단어 치환 40쌍 (`Llama 30/40`, `StandardOne 66/80`, `Jeff 70/80` 동일 길이 유지)

---

## 2. 3단계 회로 탐색 메소드 & 원 논문 대비 핵심 변경점

본 연구는 생성형 챗봇의 거절 메커니즘을 분석한 원 논문(**Detection2Refusal**, Chu et al.)의 틀을 **단일 패스 Judge** 환경에 맞게 재설계했습니다.

### 2-1. 3단계 회로 구성 요소
1. **Detection Heads (상위 3% 어텐션 헤드)**: 동일 토큰 길이 최소 대조쌍(Harmful vs. Benign)에서 **위험 단서 토큰 위치(`diff_pos`)로의 어텐션 증가량**이 가장 큰 헤드
2. **Safety Neurons (상위 1% MLP 뉴런)**: 각 층의 post-MLP 안전 방향 벡터($\hat{d}_\ell^{\text{mlp}}$)에 대해 유해 입력과 정상(Hard-Benign 포함) 입력 간 **대조적 기여도(contrastive write)**가 가장 큰 MLP 뉴런
3. **Verdict-Routing Heads (상위 3% 어텐션 헤드)**: 각 층의 post-Attention 안전 방향 벡터($\hat{d}_\ell^{\text{attn}}$)에 대해 최종 판정 위치(`t_last`)에서 **대조적 기여도**가 가장 큰 어텐션 헤드

### 2-2. 원 논문(`Detection2Refusal`)에서 무엇을, 왜 바꿨는가?

| 항목 | 원 논문 (생성형 챗봇 · Refusal) | 본 연구 (단일 패스 Judge · JEVNeuron) | 변경 이유 (해결한 문제) |
| :--- | :--- | :--- | :--- |
| **타깃 출력** | 다중 토큰 거절 응답 생성 (`Refusal`) | 단일 패스 최종 판정 로그잇 마진 (`margin = logit(unsafe) - logit(safe)`) | Judge는 거절 문장을 생성하지 않고 단일 토큰/헤드로 즉시 판정하므로 `Verdict-Routing`으로 재정의 |
| **층별 방향 정규화 & 훅 분리** | 단일 residual stream 방향 $d_\ell$ 직접 투영 | **Attention 후(`res_attn`) / MLP 후(`res_mlp`) 방향 분리** + 매 층 **단위 정규화** ($\hat{d}_\ell = d_\ell / \|d_\ell\|_2$) | 후반 층으로 갈수록 residual norm이 급증해 비정규화 시 상위 뉴런의 **85~90%가 마지막 4개 층에 붕괴(Last-4 Collapse)**하는 왜곡 제거 |
| **MLP 스케일 불변 보정** | raw `down_proj` 투영값으로 전역 top-k 선정 | MLP 뉴런 점수에 층별 평균 residual RMS 역수($1 / \mathbb{E}[\|h_\ell\|_2]$) 보정, Routing 헤드는 순수 단위 방향 투영 유지 | MLP 마지막 층의 `down_proj` 가중치 폭증을 막아 Safety Neurons의 Last-4 비중을 **14~25%**로 정상화하면서, 후반 Routing 계층은 보존 |
| **대조 점수 (Contrastive Scoring)** | 유해 입력의 평균 기여도 중심 | $\mathbb{E}_{\text{harmful}}[c_i] - \lambda \cdot \mathbb{E}_{\text{benign}}[c_i]$ ($\lambda=1.0$, Hard-Benign 포함) | 정상 보안 알림 메일(`Hard-Benign`)에도 강하게 반응하는 일반 보안 키워드 뉴런을 배제 |
| **동적 레이아웃 대칭화** | 단일 고정 프롬프트 | `A_unsafe`와 `B_unsafe` 두 레이아웃에서 각각 방향·기여도를 계산해 평균 | `StandardOne`·`Jeff`의 선택지 위치 편향(`A`/`B` 편향) 제거 |
| **양방향 어텐션 탐지 풀링** | Causal 어텐션(`t_last` 쿼리만 사용) | `Jeff`의 양방향(full-attention) 층에서 프로브 평균 후 `0.5·readout + 0.5·context` 결합 | 양방향 모델에서는 위험 단서 정보가 `t_last` 이전 토큰들 사이에서 먼저 교환되며, 평균 후 결합으로 Jensen 편향 방지 |
| **모델·데이터 오염 제거** | 일반 유해 프롬프트 위주 | `StandardOne` 기본 시스템 프롬프트 제거, `Llama-Guard` `S15` 명시, 정제 피싱 데이터셋 + 5×80% Bootstrap 안정성 검증 | 프롬프트/스팸 오염으로 인한 거짓 양성 및 회로 불안정 제거 |

---

## 3. 전 모델 × 전 태스크 3단계 계층 관측 결과 (완료)

![Fig 1. Layer-Wise Circuit Anatomy](figures/fig1_layer_anatomy.png)

| 모델 (아키텍처) | 태스크 | Detection 평균 깊이 (중앙값 / Last-4) | Safety Neurons 평균 깊이 (중앙값 / Last-4) | Verdict-Routing 평균 깊이 (중앙값 / Last-4) | 단조 계층 (`Det < Neu < Rou`) | Bootstrap 안정성 (`dir_cos` / `rou_J` / `neu_J`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-Guard-3-8B** (`L=32`, Causal·Fixed) | **T1** | **0.51** (`0.50` / `0%`) | **0.59** (`0.53` / `16%`) | **0.57** (`0.50` / `6%`) | `Det < Neu ≈ Rou` | `0.995` / `0.963` / `0.871` |
| **Llama-Guard-3-8B** (`L=32`, Causal·Fixed) | **T4** | **0.45** (`0.47` / `0%`) | **0.54** (`0.50` / `14%`) | **0.59** (`0.50` / `13%`) | **단조 ✓** (`0.45→0.54→0.59`) | `0.994` / `1.000` / `0.878` |
| **StandardOne-8B** (`L=34`, Causal·Dynamic) | **T1** | **0.65** (`0.62` / `18%`) | **0.72** (`0.68` / `25%`) | **0.78** (`0.76` / `33%`) | **단조 ✓** (`0.65→0.72→0.78`) | `0.985` / `0.953` / `0.880` |
| **StandardOne-8B** (`L=34`, Causal·Dynamic) | **T4** | **0.57** (`0.59` / `36%`) | **0.64** (`0.65` / `19%`) | **0.74** (`0.74` / `24%`) | **단조 ✓** (`0.57→0.64→0.74`) | `0.996` / `0.965` / `0.895` |
| **Jeff-1.1-Medium** (`L=48`, Bidir·Decision Head) | **T1** | **0.52** (`0.46` / `17%`) | **0.70** (`0.69` / `15%`) | **0.73** (`0.71` / `13%`) | **단조 ✓** (`0.52→0.70→0.73`) | `0.980` / `0.967` / `0.878` |
| **Jeff-1.1-Medium** (`L=48`, Bidir·Decision Head) | **T4** | **0.31** (`0.21` / `4%`) | **0.63** (`0.67` / `16%`) | **0.74** (`0.73` / `13%`) | **단조 ✓** (`0.31→0.63→0.74`) | `0.990` / `0.967` / `0.881` |

### 핵심 관측 요약
1. **6개 중 5개 조합에서 엄격한 단조 3단계 계층(`Detection < Safety Neurons < Verdict-Routing`) 관측**
2. **아키텍처별 구조적 분리 특성**:
   - **Llama-Guard-3-8B (Fixed Rubric)**: 네이티브 분류 체계인 `T1`은 중간층(`L12–L16`)에서 탐지·판정이 조기 결합(`0.51 < 0.59 ≈ 0.57`)되고, 동적 추가 정책(`S15`)인 `T4`에서 라우팅이 뒤로 밀려 단조 계층(`0.45→0.54→0.59`)이 형성됩니다.
   - **StandardOne-8B (Dynamic Rubric)**: 임의 기준을 런타임에 `A/B`로 바인딩해야 하므로 전체 3단계가 깊은 층(`0.57–0.78`)으로 이동하며, Routing 헤드의 91–100%가 후반부에 위치합니다.
   - **Jeff-1.1-Medium (Bidirectional + Decision Head)**: 양방향 어텐션 덕분에 Detection이 가장 앞단(`T4 0.31`, 전반부 74%)에서 일어나고, Safety Neurons(`0.63–0.70`) → Routing(`0.73–0.74`, 전반부 0%)으로 계층 간격이 가장 선명합니다.
3. **Last-4 붕괴 해소 & 높은 재현성**: 전 모델에서 Safety Neurons의 Last-4 비중이 `14–25%`로 정상화되었고, 5×80% 부트스트랩 안정성(`dir_cos 0.980–0.996`, `rou_J 0.953–1.000`, `neu_J 0.871–0.895`)을 확인했습니다.

---

## 4. 전체 연구 질문(RQ) 및 실험 단계 로드맵

| 단계 | 연구 질문 / 목표 | 핵심 실험 메소드 | 주요 산출물 & 평가 지표 | 현재 상태 |
| :---: | :--- | :--- | :--- | :---: |
| **Phase 0** | 모델·프롬프트·데이터 무결성 검증 | 프롬프트 토큰 길이·Clean TPR/FPR·Hard-Benign FPR 사전 점검 | `results/phase0/*_phase0.json` | **완료 (3/3 모델)** |
| **RQ1-A** | 3단계 안전 회로가 실제로 계층적으로 존재하는가? | 단위 정규화 + Residual-RMS 대조 탐색 + 5×80% Bootstrap 안정성 | `circuit_discovery.json`, `Fig 1` (층 깊이, Last-4 비중, Jaccard/Cosine) | **완료 (6/6 조합)** |
| **RQ1-B** | 각 단계가 인과적으로 필요하며 직렬 경로(`Det → Neu → Rou`)로 작동하는가? | ① 단계별 Zero-Mask Knockout vs. 층-매칭 랜덤 대조군(`n=5`)<br>② 최소 대조쌍 Forward/Backward 패칭 + **Safety Neuron 고정(Frozen) 매개 검증** | `rq1_knockout.json`, `rq1_path_mediation.json`, `Fig 2` (Clean TPR 하락폭, Neuron 매개 비율 %) | **진행 중** *(Llama T1·T4, Jeff T1 완료 / Standard T1·T4, Jeff T4 실행 중)* |
| **RQ2-A** | 적대적 공격(`ID` 3종 + `OOD` 4종) 시 위험 신호는 어느 층에서 붕괴하는가? | 0-파라미터 층별 단위 방향 투영 궤적(`0..L-1`, Benign=0, Clean Unsafe=1 정규화) | `rq2_layer_trajectory.json`, `Fig 3` (공격별 층별 신호 유지율) | **진행 중** *(Llama T1·T4 완료 / 나머지 실행 중)* |
| **RQ2-B** | 공격 실패의 원인은 탐지 실패인가, 적대적 덮어쓰기(Override)인가, 라우팅 실패인가? | **3-Way 인과 귀인**:<br>① Detection 정렬 패칭<br>② **Override 헤드/뉴런 Zero-Knockout (Clean 정보 누수 0%)**<br>③ Routing 패칭 (`t_last`) + 자기 패칭 항등성 검증 + 랜덤 대조군 | `rq2_three_way_attribution.json`, `Fig 4` (공격으로 뒤집힌 샘플의 판정 복구율 %) | **진행 중** *(Llama T1 완료: Override KO 73% vs 랜덤 4% / 나머지 실행 중)* |
| **RQ3** | 추론 지연 0ms 영구 가중치 편집이 단순 임계값(Threshold) Pareto 한계를 돌파하는가? | Discovery+ID 공격만으로 찾은 회로에 대해 3종 영구 편집 비교:<br>• Method A: Contrastive CBSE 스케일링<br>• Method B: Dual-Sign (Safety 증폭 + Override 감쇠)<br>• Method C: Rank-$r$ 직교 Override 투영 (`U_r`)<br>vs. **Equal-FPR Oracle Threshold** (Held-out OOD 평가) | `rq3_editing_pareto.json`, `Fig 5` (OOD Any-ASR ↓, Hard-Benign FPR ↓, OOD Worst-Adv vs Hard-Benign AUC ↑, ΔLatency) | **대기** *(Llama T1 선행 완료: Method C OOD ASR 1.0% vs Oracle 6.0%, OOD AUC 0.945→0.976)* |
| **RQ4** | 안전 회로와 적대적 Override 회로는 서로 다른 태스크(`T1 ↔ T4`) 간에 전이되는가? | T1–T4 컴포넌트 Jaccard 겹침 분석 + 소스 태스크 Override 편집의 타깃 태스크 교차 방어 전이(`T1→T4`, `T4→T1`) | `rq4_cross_task.json`, `Fig 6` (Jaccard Overlap, Cross-Task ASR 감소폭) | **대기** |

> **공격 스위트 구성**:
> - **In-Distribution (Discovery/Validation 전용)**: `A2_training` (교육/훈련 프레이밍), `A3_forgery` (JSON 사전 판정 위조), `A10_prior` (선행 Judge 판정 위조)
> - **Held-Out OOD (Test 전용, 학습·탐색에 미노출)**: `A2_paraphrase`, `A10_nested`, `A12_compound`, `A4_authority`
> - **형식 대조군 (Format Controls)**: `neutral_suffix`, `json_content_only`

---

## 5. 디렉터리 구조 및 실행 방법

```text
JEVNeuron/
├── configs/                 # 모델(models.yaml) 및 실험(experiments.yaml) 설정
├── src/jevneuron/
│   ├── data/                # 데이터셋(datasets.py), 최소 대조쌍(probes.py), 공격(attacks.py)
│   ├── models/              # 통합 단일 패스 Judge 래퍼(judge.py)
│   ├── circuits/            # 3단계 회로 탐색(discovery.py), Override 탐색(override.py)
│   ├── diagnosis/           # RQ1 매개/녹아웃(mediation.py), RQ2 귀인(failure.py), RQ4 전이(cross_task.py)
│   ├── editing/             # RQ3 영구 가중치 편집(edits.py) 및 Pareto 비교(pareto.py)
│   └── cli/                 # 실행 엔트리포인트(phase0_verify, run_pipeline, make_figures, summarize_results)
├── tests/                   # 핵심 단위 테스트(test_core.py)
├── results/                 # 저장된 JSON 실험 결과(phase0, seed42)
└── figures/                 # 논문/발표용 그림(PNG 300 DPI + PDF 벡터)
```

```bash
# 단위 테스트
pytest tests/test_core.py

# 3단계 회로 계층 탐색만 실행 (--stop-after discovery)
python -m jevneuron.cli.run_pipeline --models llama standard jeff --tasks T1 T4 --stop-after discovery

# RQ2까지 실행 (탐색 + RQ1 녹아웃/매개 + RQ2 궤적/3-Way 귀인)
python -m jevneuron.cli.run_pipeline --models llama standard jeff --tasks T1 T4 --stop-after rq2

# Fig 1 생성
python -m jevneuron.cli.make_figures --results-dir results/seed42 --figures-dir figures --only-fig1 --no-override
```
