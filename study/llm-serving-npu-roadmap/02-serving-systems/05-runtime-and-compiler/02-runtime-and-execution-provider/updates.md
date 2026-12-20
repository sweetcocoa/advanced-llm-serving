---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 기준일 당시 연구 및 구현 확인 항목

- AI Hub의 QNN context와 ONNX wrapper를 앱 내 compile 경로와 배포 전 precompile 경로의 차이로 비교할 수 있다. [S3]

## 2026-12-20 검토: QNN plugin 2.x와 사전 compile API 전환

- QNN 2.x는 별도 plugin EP library를 ORT에 등록하고 호환 EP device를 세션에 선택하는 방식이다. 예전 내장형 EP의 provider 이름·옵션만 사용하는 예제와 plugin 버전의 등록 절차를 구별한다. HTP의 model precision, supported operator, input shape 조건은 설치한 버전 문서에서 확인한다. [S5][S6][S7]
- Qualcomm AI Hub의 qnn_context_binary, precompiled_qnn_onnx target-runtime 옵션은 2026년 release notes에서 deprecated로 표시된다. 현재 경로는 대상 장치용 compile을 수행하고 여러 graph를 QNN context로 묶을 때 submit_compile_and_link_jobs(..., embed_in_onnx=True)로 ONNX wrapper를 만드는 선택 등을 사용한다. 외부 binary 기반 EPContext 역시 별도의 packaging 계약이다. [S8][S3][S9]
- OpenVINO 2026 NPU 일반 graph dynamic shape preview는 제한된 bounded vision 지원이다. device, model, driver, compiler version, shape를 compile cache 검증 키로 기록하고, cold session creation과 import 이후 첫/반복 추론을 각각 측정한다. [S4]
