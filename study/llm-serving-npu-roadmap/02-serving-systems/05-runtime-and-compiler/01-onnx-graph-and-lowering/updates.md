---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: IR·opset·shape와 conversion legality

- ONNX IR version과 opset_import는 각각 모델 표현의 규격과 domain별 operator 의미의 버전을 나타낸다. exporter/consumer가 같은 파일을 파싱하더라도 연산 지원은 별도다. symbolic dimension을 표시할 수 있으며 shape inference는 모든 동적 계산의 실제 shape를 확정하지 않는다. [S1][S5]
- MLIR dialect conversion은 conversion target의 legality, rewrite pattern, type conversion으로 실패 지점을 구체화한다. partial conversion에서는 알려지지 않은 연산이 남을 수 있고, full conversion에서는 전체 IR이 target에 legal해야 한다. [S6]
- [실습] 모델 import와 shape/type 검증 → target legality/partition → compiler artifact 생성 → runtime device load 및 실제 입력 실행 순으로 증거를 남긴다. IREE의 compiler target backend와 runtime HAL device, ORT의 plugin EP 등록·device 선택도 별도의 계약이다. [S7][S8][S2]
