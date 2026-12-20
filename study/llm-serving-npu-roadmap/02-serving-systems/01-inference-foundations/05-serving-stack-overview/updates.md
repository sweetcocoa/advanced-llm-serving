---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: 엔진 내부와 클러스터 control plane의 책임

vLLM V1 Architecture Overview는 HTTP 및 입력 처리를 담당하는 API process, scheduler와 KV 관리가 있는 engine core, 실제 forward를 실행하는 GPU worker, 필요에 따른 DP coordinator를 구분한다. 예를 들어 DP를 늘리면 독립 engine core와 worker 묶음이 생긴다. [S2]

여러 인스턴스를 운영할 때는 모델 실행 스택 위에 또 하나의 분산 요청 계층이 생긴다. Dynamo 최신 KV routing 문서는 frontend 뒤 worker들이 cache 상태 이벤트를 제공하며, 공유 prefix를 가진 worker와 부하 상태를 함께 고려하는 경로를 안내한다. [S5][S6]

장애 티켓은 `요청이 어떤 worker로 배정되었는가 -> engine queue와 prefix hit가 어땠는가 -> 어떤 backend/kernel이 실행되었는가` 순으로 좁힌다. 같은 API나 runtime 이름이어도 version matrix, control plane 설정, KV event/connector 구성, 병렬화 topology를 확인해야 한다. TensorRT-LLM 1.4.0rc7 문서 역시 KV layout이 다른 prefill/decode instance 간 전송을 별도 다룬다. [S4]
