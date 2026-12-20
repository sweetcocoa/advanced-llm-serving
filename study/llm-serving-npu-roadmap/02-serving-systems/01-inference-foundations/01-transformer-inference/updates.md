---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## Part 6. 엔진 문서와 release note를 같이 보는 이유

**학습자:** 이 챕터는 기초인데도 왜 엔진 문서가 들어오나요?

**교수자:** 수식만 보면 Transformer 추론이 고정된 절차처럼 보이기 쉽기 때문입니다. 하지만 실제 serving 엔진은 prefix caching, paged attention, continuous batching처럼 같은 모델을 다른 실행 경로로 돌립니다 [S3]. 이 기능들은 논문 바깥의 디테일이 아니라, 바로 앞에서 본 `prefill 낭비`와 `decode cache traffic`을 줄이기 위한 장치입니다.

**학습자:** [S4]는 직접 알고리즘 근거라기보다 최신성 근거처럼 보입니다. 이 챕터에서 너무 강하게 읽히지는 않나요?

**교수자:** [S4]는 구체 알고리즘의 근거라기보다 최신성 보조 근거입니다. 2026년에도 런타임 릴리스 노트가 계속 갱신된다는 사실 자체가, 배포 경로와 실행 최적화가 여전히 현재형 운영 문제라는 점을 보여 줍니다. 이 챕터에서 일반화의 근거는 [S1][S2][S3]이고, [S4]는 "지금도 이 영역이 움직이고 있다"는 수준으로만 읽는 편이 안전합니다.

## 2026-12-20 검토: dense·hybrid 모델의 계산표를 분리한다

기존 비용식은 모든 레이어가 full attention을 수행하고 FFN이 dense인 decoder의 근사로 사용한다. 실제 forward에는 Q/K/V와 output projection의 선형 연산, FFN, attention이 함께 있다. NVIDIA의 모델-하드웨어 co-design 설명은 hidden/FFN 폭뿐 아니라 GEMM shape와 tile 정렬에 따라 같은 이론 연산량에서도 효율이 달라질 수 있음을 보여 준다. [S5]

2026년 12월 vLLM 설계 문서의 hybrid KV manager는 full-attention 레이어와 sliding-window 레이어의 보존 토큰 수를 다르게 관리한다. 따라서 같은 문맥 길이 $T$라도 이론적인 KV 읽기량을 모든 레이어에 무조건 $T$로 대입하면 hybrid 모델의 비용을 잘못 추정할 수 있다. [S6]

실무 비교에서는 full-attention layer의 문맥 길이와 KV head/dimension을 먼저 적고, sliding-window/state layer는 각 유지 길이와 표현 바이트를 별도로 더한다. 동일 모델·입출력 길이에서 TTFT와 TPOT을 측정하고, 가중치 읽기·KV 읽기·projection 비용을 분리한다. Neuron SDK 2.34.1의 호스트 아키텍처 및 serving plugin 지원 조건도 구현 선택이 버전·환경에 의존한다는 최신 사례다. [S4]
