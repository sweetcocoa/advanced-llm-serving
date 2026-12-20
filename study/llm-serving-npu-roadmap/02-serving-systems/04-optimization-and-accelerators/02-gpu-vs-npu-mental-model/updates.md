---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: heterogeneous execution과 실제 장치 계약

- 현재 vLLM V1은 요청 스케줄링을 engine core가 담당하고 worker가 모델을 실행한다. AWS Neuron SDK 2.34.1도 runtime/호스트 환경의 지원을 별도로 관리한다. 장치 유형만으로 batch·fallback·KV 정책을 유추할 수 없다. [S3][S4]
- XDNA는 tile 단위 연산기와 local memory를 연결하는 공간적 실행 구조의 사례다. NPU마다 메모리와 스케줄링 구조가 다르다. AMD Ryzen AI 1.9 OGA는 지원 모델에 대해 NPU-only와 NPU+iGPU 경로를 제공한다. 따라서 일부 subgraph offload와 전용 생성 pipeline 전체를 제공하는 선택을 구별한다. [S5][S6]
- [실습] 모델·정밀도·shape와 실행 provider, fallback 경계, prefill/decode별 residency 및 transfer를 기록한다. OpenVINO 일반 NPU graph의 bounded dynamic shape preview와 GenAI 전용 pipeline의 길이 지원을 각각 확인한다. [S7][S8]
