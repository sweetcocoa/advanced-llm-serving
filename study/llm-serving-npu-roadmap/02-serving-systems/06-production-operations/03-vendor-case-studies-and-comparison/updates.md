---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 기준일 당시 연구 및 구현 확인 항목

- Qualcomm, AMD, Intel, Apple, Windows ML, Google TPU, Hailo, Tenstorrent를 같은 비교축으로 다시 정리할 수 있다.

## 2026-12-20 검토: 벤더별 현재 배포 artifact·device 계약

- Qualcomm AI Hub의 기존 qnn_context_binary 및 precompiled_qnn_onnx target-runtime 옵션에는 deprecation 기록이 있다. 현재 device compile 및 compile/link API에서 embedded ONNX packaging을 선택할 수 있으며, QNN 2.x는 별도 ORT plugin 패키지의 등록·device 선택 방식이다. [S19][S20][S21]
- AMD Ryzen AI 1.9 OGA는 지원 모델에서 NPU-only와 NPU+iGPU hybrid 구성을 제공한다. 과거 NPU artifact의 호환을 전제하지 말고 재생성 또는 호환표를 확인한다. Intel OpenVINO 2026의 일반 NPU dynamic shape preview와 전용 GenAI pipeline의 지원을 별개로 본다. Windows ML 2.6.93/ORT 1.30.1과 EP/device/driver 버전을 함께 기록한다. [S4][S5][S22][S9][S23]
- Apple Core ML은 computeUnits로 허용 장치 집합을 설정하고 stateful prediction은 MLState를 관리한다. 같은 state에 대한 동시 예측을 피한다. Google Cloud TPU는 single-host 및 multi-host 추론 경로를 구분하고 TPU VM 지표와 host 측 지표를 함께 관측한다. 기존 Cloud TPU API는 유지보수 경로여서 새 프로젝트의 Compute Engine/GKE 경로도 확인한다. [S24][S25][S10][S26]
- HailoRT repository는 Hailo-10/15 계열과 Hailo-8 계열에 맞는 branch를 구분한다. Tenstorrent TT-Forge의 model bring-up guide는 PyTorch/JAX용 TT-XLA, single-chip ONNX용 TT-Forge-ONNX, 기존 deprecated TT-Torch의 차이를 명시한다. [실습] 각 벤더에서 모델 형식, compile target, runtime/device version, 최초/반복 실행, 실제 실행 경계와 관측 hook을 동일한 표로 기록한다. [S14][S18][S27]
