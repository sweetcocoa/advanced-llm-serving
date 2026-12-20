---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: QDQ 형식과 실제 kernel·artifact 지원

- ONNX Runtime의 QDQ/QOperator 표현은 graph에 양자화 의미를 담는다. calibration을 수행한 뒤 quantization debugging으로 activation 차이와 graph partition을 함께 확인한다. QNN plugin의 supported operator, dtype, shape 조건도 확인한다. [S1][S3]
- OpenVINO NNCF의 INT4 weight compression은 group size, ratio와 backup precision에 따라 일부 layer를 INT8 등으로 남길 수 있다. activation quantization을 수행하는 PTQ와 weight-only compression은 모델 설정 및 평가셋을 각각 관리한다. [S5][S6]
- [실습] 동일한 calibration/evaluation 입력으로 FP 기준 모델, INT8 QDQ, 지원되는 INT4 weight-only 후보를 준비한다. compile 성공, EP 할당, 출력 차이와 TTFT/TPOT를 기록한다. device-specific NPU artifact에는 driver·runtime/compile version도 포함해 재현한다. [S4]
