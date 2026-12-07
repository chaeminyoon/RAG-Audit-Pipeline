<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">RAG Audit Pipeline</h1>

<p align="center">RAG 검색 정확도를 떨어뜨리는 데이터 품질 결함을 탐지·정량화·수리하는 진단 파이프라인</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <a href="https://github.com/chaeminyoon/RAG-Audit-Pipeline/actions/workflows/ci.yml"><img src="https://github.com/chaeminyoon/RAG-Audit-Pipeline/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/API%20keys-not%20required-success" alt="API keys not required">
</p>

RAG 검색 성능 저하의 주원인은 임베딩 모델보다 코퍼스 품질 결함인 경우가 많습니다. 중복 청크가 top-k를 점유하고, 정답처럼 보이는 distractor가 실제 답을 밀어내며, 과도한 중복 제거는 정답 문서 자체를 지웁니다. 이 도구는 각 실패 유형을 측정 가능한 검사로 만들고, 수리 전후 효과를 8셀 ablation 벤치마크로 검증합니다.

모든 설계 결정은 두 연구에 근거합니다: [Barnett et al. (CAIN 2024)](https://arxiv.org/abs/2401.05856)의 7가지 실패 지점과 [Cuconasu et al. (SIGIR 2024)](https://arxiv.org/abs/2401.14887)의 문서 분류 체계([docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md)).

---

## 아키텍처

```text
문서 (CSV / PDF)
   │
   ▼
[1] Ingest    ─── 로드 + 문장 청킹 -> 문서
   │
   ▼
[2] Scan      ─── 임베딩 · 2단계 dedup (MinHash -> 코사인) · 품질 분석
   │
   ▼
[3] Clean     ─── 중복 / 노이즈 제거, 정답은 보존
   │
   ▼
[4] Index     ─── 벡터 스토어 + BM25
   │
   ▼
[5] Retrieve  ─── dense · bm25 · hybrid (RRF) · 선택적 cross-encoder rerank
   │
   ▼
[6] Evaluate  ─── 8-cell ablation · NDCG / MRR / recall · 부트스트랩 95% CI
   │
   ▼
[7] Diagnose  ─── 실패 분류 (FP1 / FP2) · hard-distractor 분석
   │
   ▼
리포트 (Markdown)
```

**교체 가능한 백엔드**: `scan`, `index`, `retrieve`, `rerank`는 공통 인터페이스(`EmbeddingProvider`, `VectorStore`, `BaseReranker`)를 통해 기본 오프라인 로컬 백엔드(multilingual-e5 + NumPy 벡터 스토어) 또는 선택적 Cohere/Pinecone 백엔드로 동작합니다.

## 핵심 기능 및 임계값 방법론

| 기능 | 구현 방식 | 근거 |
|---|---|---|
| **2단계 중복 탐지** | MinHash/LSH 어휘 후보 생성 후 임베딩 코사인 검증 (`O(n)` 확장, 템플릿 코퍼스 과병합 방지) | 표준 dedup 관행 |
| **정적 + 동적 임계값** | 모델별 보정 기본값(`e5: 0.985`, `Cohere: 0.92`) 및 KDE-valley 자동 추정(`--threshold-mode dynamic`) | 자체 측정 |
| **Hard-distractor 분석** | 정답을 top-k 밖으로 밀어내는 문서를 쿼리 단위로 귀속 추적 | Power of Noise (SIGIR'24) |
| **실패 유형 자동 분류** | 쿼리별 실패를 `FP1`(과도한 클리닝으로 인한 정답 유실) / `FP2`(랭킹 실패)로 분류 | Seven Failure Points (CAIN'24) |
| **하이브리드 검색 & ablation** | 한국어 바이그램 BM25 + dense RRF 융합, `{원본, 클리닝} x {dense, hybrid} x {+/-rerank}` 8셀 + 부트스트랩 95% CI | 하이브리드 검색 연구 |
| **라벨 기반 클리닝 검증** | 제거한 문서의 중복 정밀도/재현율과 gold 원본 보존 여부 측정 | 통제 평가셋 |

### 정적 보정에서 동적 임계값 추론까지

코사인 유사도 분포는 임베딩 모델마다 다르므로(예: `e5` 분포가 `Cohere`보다 전반적으로 높음), 모델 간 고정 임계값을 그대로 이식하면 무관한 문서까지 삭제됩니다. 모델별 보정 기본값(`e5: 0.985`) 외에도 `--threshold-mode dynamic` 옵션은 스캔마다 코퍼스 자체 유사도 분포에서 컷오프를 추정합니다.

1. 후보쌍 코사인 분포에 가우시안 KDE를 적합해 근사 중복 모드와 단순 관련 모드 사이의 골짜기를 탐색합니다.
2. 가장 깊은 골짜기에 컷오프를 설정합니다(통제 평가셋 실측 `0.977`, `0.97–0.99` 분리 구간 내부).
3. 후보쌍이 부족하거나(`< 30`) 모드가 2개 미만이고 골짜기가 얕으면 사유를 출력한 뒤 모델별 정적 기본값으로 자동 폴백합니다.

![동적 임계치 추정](docs/images/dynamic-threshold.svg)

CLI(`--threshold-mode dynamic`), Streamlit 사이드바(`Dynamic threshold (auto)`), 또는 `.env`(`THRESHOLD_MODE=dynamic`)에서 바로 켤 수 있습니다.

## 검증된 벤치마크 결과

통제 합성 코퍼스(`222`문서, `60`쿼리, 로컬 multilingual-e5 임베딩; [reports/benchmark_moderate_two_stage_k10.md](reports/benchmark_moderate_two_stage_k10.md)) 기준 측정 결과입니다.

| 항목 | 결과 |
|---|---|
| 코퍼스 감축 | `222 -> 180` 문서 (`-19%`; 중복 `40` + 단문 `2`) |
| 중복 제거 정밀도 / 재현율 | **0.90 / 1.00** (`0`건 gold 원본 오삭제) |
| 하이브리드 NDCG@10 | **0.958** (원본 `0.948`) |
| Dense NDCG@10 | **0.925** (원본 `0.924`) |
| Cross-encoder 리랭킹 | **0.984** (원본) / **0.979** (클리닝 후) |
| 코드 조회 쿼리 하이브리드 효과 | dense `0.904` -> **hybrid 0.994** |
| 실패 진단 데모 | 잘못된 임계값(`0.92`) 입력 시 **35/60개 쿼리 `FP1` 자동 검출** |

**클리닝 vs 리랭킹 역할 구분**: 단일 검색 정확도 상승폭은 cross-encoder 리랭킹(`+0.06 NDCG`)이 가장 큽니다. 클리닝은 리랭킹을 대체하는 것이 아니라, 정답 손실 없이 인덱스 크기를 `19%` 줄여 하이브리드 NDCG@10(`0.948 -> 0.958`)을 개선하고 잘못된 임계값 설정 시 `FP1` 가드레일로 치명적 정답 유실을 차단하는 상호보완적 역할을 합니다.

> 평가셋은 [Power of Noise 분류 체계](docs/RESEARCH_NOTES.md)(`gold`, `relevant`, `related`, `irrelevant` + 중복/노이즈 결함)로 라벨링된 통제 합성 코퍼스(`scripts/generate_eval_dataset.py`)로, 실패 원인을 데이터 결함 단위로 정확히 귀속할 수 있습니다.

## 구현 중 발견한 엔지니어링 교훈

측정 파이프라인을 구축하며 직접 발견하고 수정한 4가지 결함입니다.

1. **임베딩 유사도 스케일은 모델 간 이식이 불가능합니다.** Cohere 기준 임계값 `0.92`를 `e5`에 적용하면 222건 중 196건이 삭제되어 hit rate가 `1.0 -> 0.17`로 급락했습니다. 프로바이더가 모델별 보정 기본값(`e5: 0.985`)을 직접 제공하도록 수정했습니다.
2. **"가장 긴 문서 유지" 휴리스틱은 원본을 파괴합니다.** 공백·접두사가 추가된 오염 사본이 깨끗한 원본보다 길어 15개 gold 원본이 삭제됐습니다. 타이포그래피 노이즈가 가장 적은 사본을 남기도록 교체했습니다.
3. **단순 NDCG는 중복 제거를 오탐 감점합니다.** 정답 목록에 중복 사본이 남아 있으면 중복을 지웠을 때 미회수로 계산됩니다(`0.93 -> 0.78`). 코퍼스 존재 기반 평가와 사실(fact) 단위 recall을 추가했습니다.
4. **전체 정답 집합 기준 IDCG 정규화가 필수입니다.** 검색된 목록 내부에서만 NDCG를 정규화하면 관련 문서 3개 중 1개만 찾아도 `1.0`으로 계산되는 왜곡이 생깁니다. 표준 전체 집합 IDCG로 고정하고 단위 테스트로 잠갔습니다.

## CLI 실행 화면

단일 명령으로 스캔, 클리닝, 8-cell ablation, 라벨 기반 진단을 모두 실행합니다(노트북 CPU 약 40초, API 키 불필요):

![benchmark run](docs/images/cli-benchmark.svg)

일부러 잘못된 임계값(`0.92`)을 전달하면 60개 쿼리 중 35개가 정답을 잃었음을 `FP1`으로 자동 경고합니다:

![failure diagnosis](docs/images/cli-failure-demo.svg)

실행마다 공유 가능한 Markdown 리포트(`reports/*.md`)가 함께 생성됩니다:

![generated report](docs/images/report-preview.svg)

## 설치 및 실행

**API 키 없이 동작합니다**(기본값: 로컬 `sentence-transformers` + 인메모리 NumPy 벡터 스토어).

```bash
git clone https://github.com/chaeminyoon/RAG-Audit-Pipeline.git
cd RAG-Audit-Pipeline
pip install -r requirements.txt
cp .env.example .env

# Streamlit UI 실행
python -m streamlit run src/main.py

# 또는 CLI 벤치마크 실행
python scripts/generate_eval_dataset.py
python scripts/benchmark.py --strategy moderate

# 동적 KDE 임계값 추정 실행
python scripts/benchmark.py --threshold-mode dynamic

# 잘못된 임계값(0.92)으로 FP1 정답 파괴 진단 재현
python scripts/benchmark.py --duplicate-threshold 0.92 --dedup-method embedding

# 테스트 실행
pytest -q tests/
```

Cohere/Pinecone을 사용하려면 `.env`에서 `EMBEDDING_BACKEND=cohere`, `VECTOR_BACKEND=pinecone`과 API 키를 설정하면 됩니다.

## 프로젝트 구조

```text
RAG-Audit-Pipeline/
├── src/
│   ├── main.py                  # Streamlit 앱
│   ├── embeddings/              # EmbeddingProvider: local(e5) | cohere
│   ├── vectordb/                # VectorStore: local(numpy) | pinecone
│   ├── retrieval/               # BM25 (한국어 바이그램) + RRF 하이브리드
│   ├── scanner/
│   │   ├── scanner.py           # 스캔 오케스트레이터
│   │   ├── noise_detector.py    # 중복 탐지 (embedding | two_stage | dynamic)
│   │   ├── minhash_dedup.py     # MinHash/LSH 후보 생성
│   │   ├── distractor_analyzer.py # Hard distractor + FP1/FP2 분류
│   │   ├── text_analyzer.py     # 텍스트 품질 검사 (6개 이슈 유형)
│   │   └── cleaner.py           # 클리닝 전략 (3단계)
│   ├── evaluator/               # 표준 NDCG/MRR 지표, 리랭커, 8-cell 비교
│   ├── evalgen/                 # 통제 평가셋 생성기
│   └── ingest/                  # CSV/PDF 파서 및 청커
├── scripts/
│   ├── generate_eval_dataset.py # 평가셋 생성 CLI
│   └── benchmark.py             # 8셀 ablation 벤치마크 CLI
├── tests/                       # Pytest 회귀 테스트 (CI 검증)
├── docs/RESEARCH_NOTES.md       # 근거 연구 원문 검증 노트
└── data/eval/                   # 로컬 생성 평가셋 (`scripts/generate_eval_dataset.py` 실행 시 생성, 222 docs / 60 queries)
```

## 한계와 다음 단계

- **통제 합성 평가셋**: 원인 귀속 분석에는 유리하지만 실제 스크랩 코퍼스의 잡음 다양성을 다 담지 못하므로 공개 실데이터 벤치마크 검증이 다음 단계입니다.
- **GT 쿼리 의존성**: distractor 분석은 정답 쿼리가 필요하며, GT 없는 코퍼스용 쿼리 합성 근사는 미구현 상태입니다.
- **단문 위주 평가셋**: 청크 크기 스윕 벤치마크는 장문 코퍼스가 필요해 보류 중입니다.
- **CLI 리포트 전용 진단 뷰**: distractor 및 `FP1`/`FP2` 분류 상세 뷰는 현재 CLI/Markdown 리포트에만 노출됩니다.

## 참고 문헌 및 라이선스

- Barnett et al., *Seven Failure Points When Engineering a RAG System*, CAIN 2024 ([arXiv:2401.05856](https://arxiv.org/abs/2401.05856))
- Cuconasu et al., *The Power of Noise: Redefining Retrieval for RAG Systems*, SIGIR 2024 ([arXiv:2401.14887](https://arxiv.org/abs/2401.14887))
- 원문 검증 노트: [docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md) · 라이선스: [MIT](LICENSE)
