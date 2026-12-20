---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: QNN 2.x 독립 plugin과 session device 선택

- QNN EP 2.x는 별도 패키지에서 library를 등록하고 ORT의 EP device 목록에서 호환 장치를 선택하는 plugin 구조다. 본문에 등장하는 기존 QNNExecutionProvider 옵션은 legacy API 사례로 읽는다. GenAI QNN workflow도 QNN/Genie 모델 artifact와 plugin 환경을 함께 준비한다. [S8][S9][S10][S11]
- [실습] 먼저 EP library가 맞는 ORT ABI·QAIRT version으로 등록됐는지, 다음으로 HTP device가 session에 선택됐는지, 실제 graph 및 profile에서 QNN partition과 CPU 작업이 어떻게 나뉘었는지 확인한다. fallback 차단 run을 coverage 진단용으로 별도 실행한다. [S8][S12]
- 다른 경로의 현재 버전도 매칭한다. Windows ML의 2.6.93은 ORT 1.30.1을 포함하며, Ryzen AI 1.9 OGA에서는 지원 모델의 NPU-only/hybrid 배치와 artifact 호환 구분이 필요하다. [S13][S3]
