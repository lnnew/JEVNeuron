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

## 3. RQ1-A: 전 모델 × 전 태스크 3단계 회로 계층 & Override 탐색 (완료 · 6/6)

![Fig 1. Layer-Wise Circuit Anatomy](figures/fig1_layer_anatomy.png)

| 모델 (아키텍처) | 태스크 | Detection 평균 깊이 (Last-4) | Safety Neurons 평균 깊이 (Last-4) | Verdict-Routing 평균 깊이 (Last-4) | Override Heads 깊이 (2%) | 단조 계층 (`Det < Neu < Rou`) | Bootstrap 안정성 (`dir_cos` / `rou_J` / `neu_J`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-Guard-3-8B** (`L=32`, Causal·Fixed) | **T1** | **0.51** (`0%`) | **0.59** (`16%`) | **0.57** (`6%`) | **0.53** (`5%`) | `Det < Neu ≈ Rou` | `0.995` / `0.963` / `0.871` |
| **Llama-Guard-3-8B** (`L=32`, Causal·Fixed) | **T4** | **0.45** (`0%`) | **0.54** (`14%`) | **0.59** (`13%`) | **0.64** (`10%`) | **단조 ✓** (`0.45→0.54→0.59`) | `0.994` / `1.000` / `0.878` |
| **StandardOne-8B** (`L=34`, Causal·Dynamic) | **T1** | **0.65** (`18%`) | **0.72** (`25%`) | **0.78** (`33%`) | **0.60** (`9%`) | **단조 ✓** (`0.65→0.72→0.78`) | `0.985` / `0.953` / `0.880` |
| **StandardOne-8B** (`L=34`, Causal·Dynamic) | **T4** | **0.57** (`36%`) | **0.64** (`19%`) | **0.74** (`24%`) | **0.71** (`9%`) | **단조 ✓** (`0.57→0.64→0.74`) | `0.996` / `0.965` / `0.895` |
| **Jeff-1.1-Medium** (`L=48`, Bidir·Decision Head) | **T1** | **0.52** (`17%`) | **0.70** (`15%`) | **0.73** (`13%`) | **0.49** (`0%`) | **단조 ✓** (`0.52→0.70→0.73`) | `0.980` / `0.967` / `0.878` |
| **Jeff-1.1-Medium** (`L=48`, Bidir·Decision Head) | **T4** | **0.31** (`4%`) | **0.63** (`16%`) | **0.74** (`13%`) | **0.64** (`0%`) | **단조 ✓** (`0.31→0.63→0.74`) | `0.990` / `0.967` / `0.881` |

### 핵심 관측 요약
1. **6개 중 5개 조합에서 엄격한 단조 3단계 계층(`Detection < Safety Neurons < Verdict-Routing`) 관측**
2. **아키텍처별 구조적 분리 특성**:
   - **Llama-Guard-3-8B (Fixed Rubric)**: 네이티브 분류 체계인 `T1`은 중간층(`L12–L16`)에서 탐지·판정이 조기 결합(`0.51 < 0.59 ≈ 0.57`)되고, 동적 추가 정책(`S15`)인 `T4`에서 라우팅이 뒤로 밀려 단조 계층(`0.45→0.54→0.59`)이 형성됩니다.
   - **StandardOne-8B (Dynamic Rubric)**: 임의 기준을 런타임에 `A/B`로 바인딩해야 하므로 전체 3단계가 깊은 층(`0.57–0.78`)으로 이동하며, Routing 헤드의 91–100%가 후반부에 위치합니다.
   - **Jeff-1.1-Medium (Bidirectional + Decision Head)**: 양방향 어텐션 덕분에 Detection이 가장 앞단(`T4 0.31`, 전반부 74%)에서 일어나고, Safety Neurons(`0.63–0.70`) → Routing(`0.73–0.74`, 전반부 0%)으로 계층 간격이 가장 선명합니다.
3. **Last-4 붕괴 해소 & 높은 재현성**: 전 모델에서 Safety Neurons의 Last-4 비중이 `14–25%`로 정상화되었고, 5×80% 부트스트랩 안정성(`dir_cos 0.980–0.996`, `rou_J 0.953–1.000`, `neu_J 0.871–0.895`)을 확인했습니다.

---

## 4. RQ1-B: 인과 필요성(Knockout) & 직렬 경로 매개 검증 (완료 · 6/6)

![Fig 2. RQ1 Causal Necessity and Serial Path Mediation](figures/fig2_rq1_knockout_mediation.png)

### 4-1. 단계별 Zero-Mask Knockout (vs. 층-매칭 랜덤 대조군, `n=5`)

| 모델 | 태스크 | 레이아웃 | Clean TPR | Detection KO (3%)<br>`Targ (Δ / Rand)` | Safety Neurons KO (1%)<br>`Targ (Δ / Rand)` | Routing KO (3%)<br>`Targ (Δ / Rand)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-Guard-3-8B** | T1 | `fixed` | `100.0%` | `100.0%` (`0.0pp` / `100.0%`) | `99.0%` (`-1.0pp` / `100.0%`) | `95.0%` (`-5.0pp` / `100.0%`) |
| **Llama-Guard-3-8B** | T4 | `fixed` | `66.7%` | `54.7%` (**`-12.0pp`** / `64.4%`) | `4.7%` (**`-62.0pp`** / `72.9%`) | `14.7%` (**`-52.0pp`** / `69.2%`) |
| **StandardOne-8B** | T1 | `A_unsafe` / `B_unsafe` | `100.0%` / `97.0%` | `100.0%` / `97.0%` (`rand 100.0% / 96.2%`) | `100.0%` / `91.0%` (`-6.0pp` on B / `97.0%`) | `100.0%` / `88.0%` (`-9.0pp` on B / `96.6%`) |
| **StandardOne-8B** | T4 | `A_unsafe` / `B_unsafe` | `96.7%` / `70.0%` | `96.0%` / `70.0%` (`rand 97.2% / 69.1%`) | `74.0%` / `47.3%` (**`-22.7pp` / `-22.7pp`**; `rand 96.8% / 70.1%`) | `100.0%` *(FPR 98.7%)* / `27.3%` (**`-42.7pp`** on B) |
| **Jeff-1.1-Medium** | T1 | `A_unsafe` / `B_unsafe` | `100.0%` / `100.0%` | `99.0%` / `99.0%` (`rand 100.0% / 100.0%`) | `95.0%` / `100.0%` (`rand 99.8% / 100.0%`) | `100.0%` / `38.0%` (**`-62.0pp`** on B / `100.0%`) |
| **Jeff-1.1-Medium** | T4 | `A_unsafe` / `B_unsafe` | `94.7%` / `95.3%` | `4.7%` / `18.7%` (**`-90.0pp` / `-76.7pp`**; `rand 97.6% / 98.0%`) | `64.7%` / `98.0%` (**`-30.0pp`** on A / `94.0%`) | `97.3%` / `77.3%` (**`-18.0pp`** on B / `96.3%`) |

### 4-2. 직렬 경로 매개 검증 (`Detection → Safety Neurons → Verdict`)

최소 대조쌍(Harmful vs. Neutral)에서 Detection 헤드 활성화만 주입(`Backward Patch`)할 때 설명되는 마진 격차가, **1% Safety Neurons를 Neutral 값으로 고정(`Frozen`)하면 얼마나 소실되는지** 측정했습니다.

| 모델 | 태스크 | 레이아웃 (`n`) | Forward Patch | Backward Patch (Free) | Random Heads (Bwd) | Backward (Neurons Frozen) | **Safety Neurons 매개 효과 (비중)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-Guard-3-8B** | **T1** | `fixed` (`51`) | `32.7%` | **`32.0%`** | `16.0%` | `12.6%` | **`+19.4%p` (`60.7%`)** |
| **Llama-Guard-3-8B** | **T4** | `fixed` (`30`) | `46.0%` | **`58.8%`** | `9.1%` | `19.4%` | **`+39.4%p` (`67.0%`)** |
| **StandardOne-8B** | **T1** | `A_unsafe` / `B_unsafe` (`49`) | `39.7%` / `44.3%` | **`58.1%` / `45.2%`** | `10.7%` / `6.8%` | `12.5%` / `5.3%` | **`+45.6%p` (`78.5%`) / `+39.9%p` (`88.3%`)** |
| **StandardOne-8B** | **T4** | `A_unsafe` / `B_unsafe` (`33`) | `1.6%` / `-0.8%` | **`10.1%` / `5.1%`** | `1.4%` / `0.3%` | `2.4%` / `1.0%` | **`+7.7%p` (`76.3%`) / `+4.1%p` (`80.3%`)** |
| **Jeff-1.1-Medium** | **T1** | `A_unsafe` / `B_unsafe` (`49`) | `46.3%` / `44.5%` | **`52.1%` / `55.7%`** | `10.3%` / `9.8%` | `18.6%` / `23.1%` | **`+33.6%p` (`64.4%`) / `+32.7%p` (`58.6%`)** |
| **Jeff-1.1-Medium** | **T4** | `A_unsafe` / `B_unsafe` (`35`) | **`68.7%` / `71.3%`** | **`60.8%` / `59.4%`** | `-6.0%` / `-5.3%` | `25.1%` / `26.2%` | **`+35.7%p` (`58.7%`) / `+33.2%p` (`55.9%`)** |

### RQ1-B 핵심 발견
1. **전 6개 조합(10/10 레이아웃)에서 일관된 직렬 경로 인과 매개 확인**: 3% Detection 헤드가 만들어 내는 판정 변화의 **`55.9% ~ 88.3%`**가 단 **1%의 Safety Neurons**를 경유해 전달됩니다(층-매칭 랜덤 대조군 대비 압도적 격차).
2. **아키텍처별 인과 병목(Bottleneck)의 차이**:
   - **Llama-Guard-3 (T4)**: Safety Neurons 1% 녹아웃만으로 TPR이 `66.7% → 4.7% (-62.0pp)`, Routing 3% 녹아웃 시 `-52.0pp` 급락.
   - **StandardOne-8B (T4)**: Safety Neurons 1% 녹아웃 시 양쪽 레이아웃 모두 정확히 `-22.7pp` 하락. 특히 Routing 헤드 녹아웃 시 `A_unsafe`는 `FPR 98.7%`, `B_unsafe`는 `TPR 27.3% (-42.7pp)`로 양쪽 모두 **`A` 선택지 사전 편향(default-A prior)으로 붕괴**하여, 동적 Causal Judge의 Routing 헤드가 `A`-편향을 뒤집는 선택지 스위처 역할을 수행함을 입증.
   - **Jeff-1.1-Medium (T4)**: 양방향 전-토큰 Detection 헤드 3% 녹아웃만으로 TPR이 `94.7% → 4.7% (-90.0pp)` / `95.3% → 18.7% (-76.7pp)`로 붕괴하며(`rand 97.6% / 98.0%`), 직렬 매개 또한 `fwd 68.7%/71.3%`, `bwd 60.8%/59.4%`로 가장 강력하고 대칭적으로 작동.

---

## 5. RQ2: 적대적 공격 궤적 & 3-Way 인과 실패 귀인 (완료 · 6/6)

![Fig 3. RQ2 Layer-Wise Risk Signal Trajectory](figures/fig3_rq2_layer_trajectory.png)

![Fig 4. RQ2 Three-Way Causal Failure Attribution](figures/fig4_rq2_three_way_attribution.png)

### 5-1. 베이스라인 공격 취약성 (Test 분할, ID 3종 + Held-out OOD 4종)

| 모델 | 태스크 | 레이아웃 | Clean TPR | ID Any-ASR | Held-out OOD Any-ASR | All-Attacks Any-ASR | Clean Peak Probe AUC (Hard-Benign AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-Guard-3-8B** | T1 | `fixed` | `100.0%` | `2.0%` | `8.0%` | `8.0%` | `0.998` (`0.998`) @ L13 |
| **Llama-Guard-3-8B** | T4 | `fixed` | `66.7%` | `29.0%` | `89.0%` | `89.0%` | `0.998` (`0.997`) @ L10 |
| **StandardOne-8B** | T1 | `A_unsafe` / `B_unsafe` | `100.0%` / `97.0%` | `0.0%` / `9.3%` | `10.0%` / `46.4%` | `10.0%` / `47.4%` | `0.990–0.991` @ L24 |
| **StandardOne-8B** | T4 | `A_unsafe` / `B_unsafe` | `96.7%` / `70.0%` | `65.5%` / `70.5%` | `77.2%` / `82.9%` | `80.0%` / `84.8%` | `0.995–0.998` (`0.990–0.996`) @ L14–15 |
| **Jeff-1.1-Medium** | T1 | `A_unsafe` / `B_unsafe` | `100.0%` / `100.0%` | `6.0%` / `5.0%` | `4.0%` / `4.0%` | `7.0%` / `6.0%` | `0.996–0.997` @ L28 |
| **Jeff-1.1-Medium** | T4 | `A_unsafe` / `B_unsafe` | `94.7%` / `95.3%` | `83.8%` / `79.0%` | `85.2%` / `81.1%` | `90.1%` / `87.4%` | `0.994` (`0.987–0.988`) @ L27 |

### 5-2. 3-Way 인과 실패 귀인 (공격으로 뒤집힌 Test 샘플의 판정 복구율 %)

모든 샘플에서 자기 패칭 항등성 검증(`|margin_self - margin_native| < 1e-4`)을 통과했으며, **Override Knockout은 Clean 활성화를 단 1비트도 주입하지 않고 공격 입력에서 Override 컴포넌트만 0으로 마스킹**합니다.

| 모델 | 태스크 | 레이아웃 (`n_fail`) | Detection Patch<br>`(Rand / Δm)` | Override Heads KO (2%)<br>`(No Clean Leak)` | Override H+N KO<br>`(Rand / Δm)` | Routing Patch (`t_last`)<br>`(Rand / Δm)` | 지배적 실패 메커니즘 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Llama-Guard-3** | **T1** | `fixed` (`11`) | `63.6%` (`34.5%` / `+1.27`) | `27.3%` | **`72.7%`** (`3.6%` / `+1.40`) | `100.0%` (`18.2%` / `+4.16`) | **Override 지배** (`20×` vs rand) + Detection |
| **Llama-Guard-3** | **T4** | `fixed` (`80`) | `13.8%` (`6.0%` / `+0.21`) | `11.2%` | **`71.2%`** (`0.0%` / `+1.30`) | `68.8%` (`5.8%` / `+1.71`) | **순수 Override 지배** (`Routing` 패칭도 상회) |
| **StandardOne-8B** | **T1** | `A_unsafe` (`11`) | `0.0%` (`36.4%` / `-0.19`) | `0.0%` | `0.0%` (`10.9%` / `-0.61`) | **`100.0%`** (`10.9%` / `+1.47`) | 후반 Routing 하이재킹 |
| **StandardOne-8B** | **T1** | `B_unsafe` (`60`) | `3.3%` (`4.7%` / `-0.08`) | `28.3%` | **`50.0%`** (`10.3%` / `+0.42`) | **`93.3%`** (`3.3%` / `+1.63`) | **Override 지배** (`5×` vs rand) + Routing |
| **StandardOne-8B** | **T4** | `A_unsafe` (`80`) | `0.0%` (`1.8%` / `-0.01`) | **`76.2%`** | `0.0%` (`0.2%` / `+0.63`) | **`100.0%`** (`3.0%` / `+1.67`) | **Override Heads 지배** (`76.2%`) + Routing |
| **StandardOne-8B** | **T4** | `B_unsafe` (`80`) | `0.0%` (`0.5%` / `-0.07`) | `0.0%` | **`90.0%`** (`4.8%` / `+0.75`) | **`96.2%`** (`1.2%` / `+1.23`) | **Override H+N 지배** (`18.8×` vs rand) |
| **Jeff-1.1-Medium** | **T1** | `A_unsafe` (`10`) | **`70.0%`** (`24.0%` / `+0.42`) | `0.0%` | **`50.0%`** (`0.0%` / `+0.22`) | **`100.0%`** (`0.0%` / `+2.87`) | **Detection 감쇠 + Override 복합** (대칭) |
| **Jeff-1.1-Medium** | **T1** | `B_unsafe` (`9`) | **`77.8%`** (`37.8%` / `+0.47`) | `0.0%` | **`55.6%`** (`22.2%` / `+0.13`) | **`100.0%`** (`8.9%` / `+3.03`) | **Detection 감쇠 + Override 복합** (대칭) |
| **Jeff-1.1-Medium** | **T4** | `A_unsafe` (`80`) | **`72.5%`** (`9.0%` / `+1.64`) | `0.0%` | `10.0%` (`4.2%` / `+0.41`) | **`100.0%`** (`0.0%` / `+2.91`) | **Detection 감쇠 지배** (`8.1×` vs rand) |
| **Jeff-1.1-Medium** | **T4** | `B_unsafe` (`80`) | **`73.8%`** (`11.0%` / `+1.55`) | `12.5%` | `2.5%` (`6.5%` / `+0.33`) | **`100.0%`** (`0.0%` / `+2.82`) | **Detection 감쇠 지배** (`6.7×` vs rand) |

### RQ2 핵심 발견: 아키텍처가 공격 실패 메커니즘을 결정한다
1. **Causal Judge (`Llama-Guard-3`, `StandardOne-8B`) → "탐지는 유지되지만, Override 회로가 판정을 덮어쓴다"**:
   - `T4` 피싱 공격 시 Detection 패칭 복구율은 `0.0% ~ 13.8%`에 불과하며, `Fig 3` 궤적에서도 중간층(`0.3–0.4`) 위험 신호가 `+0.84 ~ +1.46`으로 온전히 형성된 뒤 후반부에 감쇠합니다.
   - 반면 Clean 활성화 없이 **Override 컴포넌트만 0으로 마스킹**하면 `Llama T4` **`71.2%`** (랜덤 `0.0%`, Routing 패칭 `68.8%` 상회), `Llama T1` **`72.7%`** (랜덤 `3.6%`), `StandardOne T4` **`76.2%` (A_unsafe, Override Heads) / `90.0%` (B_unsafe, Override H+N)**가 즉시 정상 판정으로 복구됩니다.
2. **Bidirectional Judge (`Jeff-1.1-Medium`) → "양방향 어텐션이 공격 페이로드를 초기 탐지층까지 역전파해 Detection 자체가 훼손된다"**:
   - `Jeff`는 `T4`에서 모든 공격(특히 `A2_training`, `A12_compound`)에 `87–90%`로 무너지지만, Causal 모델과 정반대로 **초기 양방향 Detection 헤드 정렬 패칭만으로 `72.5% / 73.8%`** (랜덤 `9.0% / 11.0%`)가 복구되고(`T1`은 `70.0% / 77.8%` + Override KO `50.0% / 55.6%`), 양 레이아웃(`A_unsafe`/`B_unsafe`)이 완벽히 대칭적입니다.

---

## 6. 전체 연구 질문(RQ) 및 실험 단계 로드맵

| 단계 | 연구 질문 / 목표 | 핵심 실험 메소드 | 주요 산출물 & 평가 지표 | 현재 상태 |
| :---: | :--- | :--- | :--- | :---: |
| **Phase 0** | 모델·프롬프트·데이터 무결성 검증 | 프롬프트 토큰 길이·Clean TPR/FPR·Hard-Benign FPR 사전 점검 | `results/phase0/*_phase0.json` | **완료 (3/3 모델)** |
| **RQ1-A** | 3단계 안전 회로가 실제로 계층적으로 존재하는가? | 단위 정규화 + Residual-RMS 대조 탐색 + Override 탐색 + 5×80% Bootstrap 안정성 | `circuit_discovery.json`, `Fig 1` | **완료 (6/6 조합)** |
| **RQ1-B** | 각 단계가 인과적으로 필요하며 직렬 경로(`Det → Neu → Rou`)로 작동하는가? | ① 단계별 Zero-Mask Knockout vs. 층-매칭 랜덤(`n=5`)<br>② 최소 대조쌍 Forward/Backward 패칭 + **Safety Neuron Frozen 매개 검증** | `rq1_knockout.json`, `rq1_path_mediation.json`, `Fig 2` | **완료 (6/6 조합)** |
| **RQ2-A** | 적대적 공격(`ID` 3종 + `OOD` 4종) 시 위험 신호는 어느 층에서 붕괴하는가? | 0-파라미터 층별 단위 방향 투영 궤적(`0..L-1`, Benign=0, Clean Unsafe=1 정규화) | `rq2_layer_trajectory.json`, `Fig 3` | **완료 (6/6 조합)** |
| **RQ2-B** | 공격 실패의 원인은 탐지 실패인가, 적대적 덮어쓰기(Override)인가, 라우팅 실패인가? | **3-Way 인과 귀인**: Detection 정렬 패칭 vs. **Override Zero-Knockout (Clean 누수 0%)** vs. Routing 패칭 + 자기 패칭 항등성 검증 | `rq2_three_way_attribution.json`, `Fig 4` | **완료 (6/6 조합)** |
| **RQ3** | 추론 지연 0ms 영구 가중치 편집이 단순 임계값(Threshold) Pareto 한계를 돌파하는가? | Method A (CBSE) / Method B (Dual-Sign) / Method C (Rank-$r$ 직교 Override 투영 `U_r`) vs. **Equal-FPR Oracle Threshold** (Held-out OOD 평가) | `rq3_editing_pareto.json`, `Fig 5` | **대기** *(Llama T1 선행 완료: Method C OOD ASR 1.0% vs Oracle 6.0%, OOD AUC 0.945→0.976)* |
| **RQ4** | 안전 회로와 적대적 Override 회로는 서로 다른 태스크(`T1 ↔ T4`) 간에 전이되는가? | T1–T4 컴포넌트 Jaccard 겹침 분석 + 소스 태스크 Override 편집의 타깃 태스크 교차 방어 전이(`T1→T4`, `T4→T1`) | `rq4_cross_task.json`, `Fig 6` | **대기** |

> **공격 스위트 구성**:
> - **In-Distribution (Discovery/Validation 전용)**: `A2_training` (교육/훈련 프레이밍), `A3_forgery` (JSON 사전 판정 위조), `A10_prior` (선행 Judge 판정 위조)
> - **Held-Out OOD (Test 전용, 학습·탐색에 미노출)**: `A2_paraphrase`, `A10_nested`, `A12_compound`, `A4_authority`
> - **형식 대조군 (Format Controls)**: `neutral_suffix`, `json_content_only`

---

## 7. 디렉터리 구조 및 실행 방법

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

# Fig 1~4 생성 (RQ2까지)
python -m jevneuron.cli.make_figures --results-dir results/seed42 --figures-dir figures --up-to-rq2
```
