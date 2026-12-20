---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 기준일 당시 연구 및 구현 확인 항목

- 2026년 공식 문서에 나온 클라우드 최적화와 온디바이스 런타임 흐름을 한 그림으로 연결한다.

## 2026-12-20 검토: 배치 경계와 네트워크·장치 계약의 현재 선택지

- 클라우드에서는 vLLM의 분리형 prefill 및 context parallelism을 비교한다. P/D 분리는 phase별 pool을 독립 운영하며 KV 전송을 수반하고, context parallelism은 하나의 긴 attention context를 rank에 분산한다. speculative decoding은 후보 생성 비용과 승인율에 따라 이득이 달라진다. [S1][S7][S2]
- edge에서는 Windows ML catalog로 EP를 준비하거나 BYO EP를 앱에 포함할 수 있다. 현재 QNN 2.x plugin, Ryzen AI 1.9의 NPU-only/hybrid 지원 모델, OpenVINO GenAI NPU pipeline은 장치·version·artifact를 함께 검증해야 하는 배치 사례다. [S3][S8][S9][S5][S10]
- [설계 예시] 오프라인 회의 요약은 로컬 지원 모델을 기준으로 메모리, TTFT/TPOT, 전력 및 네트워크 없는 cold start를 테스트한다. 서버 fallback을 허용하는 제품은 사용 동의, 전송 데이터 범위, 오류 시 정책과 왕복 지연을 명시한다. cloud와 edge의 품질, usable response 비율, 입력/출력 길이 조건을 맞춰 비교한다.
