---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: portable artifact 호환과 target/runtime 분리

- MLIR dialect conversion의 conversion target legality, type converter, rewrite pattern을 기준으로 실패를 좁힌다. partial conversion을 통과한 IR에는 미변환 연산이 남을 수 있고 full conversion은 전체 IR이 legal해야 한다. [S5]
- StableHLO portable artifact는 명세의 backward compatibility 5년, forward compatibility 2년 보장을 갖는다. 이전 consumer가 모르는 새 feature를 쓰는 artifact는 forward compatibility 조건에 해당하지 않는다. raw textual IR에는 같은 계약을 적용할 수 없다. [S6]
- IREE deployment configuration에서 compiler target backend와 runtime HAL device를 서로 맞춰야 한다. 예를 들어 CPU와 Vulkan 등 GPU 경로는 각각 driver·runtime 조건을 가진다. 특정 NPU 지원은 target 및 device 문서로 확인한다. [실습] portable IR의 version, lowering 결과, target에 맞춘 module, device load 성공과 실제 출력 검증을 단계별로 기록한다. [S7][S4]
