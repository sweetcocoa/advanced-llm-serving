---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: tile-local memory와 전용 LLM 실행 경로

- AMD XDNA의 tile-local memory와 spatial dataflow는 이 챕터의 데이터 이동·재사용 관점을 구체화한다. tile 경계 통신, SRAM 사용량, 외부 메모리 traffic를 별도 비용으로 본다. NPU마다 tile·DMA·memory 구조의 세부 계약은 다르다. [S5]
- Qualcomm QNN 2.x는 ORT에 독립 plugin EP로 등록하고 장치/지원 graph를 결정한다. OpenVINO 2026 일반 NPU graph의 bounded dynamic shape preview는 vision 모델 중심의 제한된 지원이며 driver 및 compiler 조건을 확인해야 한다. GenAI 전용 NPU pipeline의 prompt 길이 지원은 별도 기능이다. [S2][S4][S6]
- AMD Ryzen AI 1.9 OGA에서 호환 모델과 artifact를 확보하면 NPU-only 또는 hybrid 실행이 가능하다. [실습] 반복 block offload와 전용 생성 pipeline을 서로 다른 후보로 놓고 첫 실행, steady decode, peak memory, fallback 여부를 동일 조건으로 계측한다. [S7]
