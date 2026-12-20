---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## Part 6. 최신 문서는 이론 증명이 아니라 운영 기준선이다

**학습자:** 브리프의 최신성 문장이 꽤 강한데, [S3]와 [S4]는 이 장의 핵심 공식을 직접 뒷받침하는 자료는 아니지 않나요?

**교수자:** 맞습니다. [S3]는 최신 serving 문서 기준선이고, [S4]는 `AWS Neuron SDK 2.34.1 release notes`처럼 runtime 표면이 계속 바뀌는 현실을 보여 주는 자료입니다. 둘 다 Roofline 자체를 새로 설명하는 문서는 아닙니다.

**교수자:** 그래서 이 장에서 [S3][S4]의 역할은 제한적입니다. `정적 FLOPs 표만 보고 진단을 끝내지 말라`는 운영 기준선을 주는 데 쓰고, memory-bandwidth 판단의 직접 근거는 여전히 [S2]와 Part 1-4의 비용 분해에서 가져옵니다. 다시 말해 `bytes moved를 따로 다시 세는 습관`은 이 장의 실무 해석이고, [S3][S4]는 그 해석이 여전히 현재형 문제라는 점을 보조하는 기준선입니다.

**학습자:** 최신성 근거는 `항상 bandwidth가 병목이다`가 아니라, runtime이 바뀌어도 memory movement를 계속 계측해야 한다는 쪽으로 읽어야겠네요.

**교수자:** 그렇습니다. 아래 참고 이미지 2는 Part 1-4의 `decode bytes moved` 판단을 붙잡는 수업용 도식이고, [S3][S4]는 그런 판단을 정적인 교과서 문장으로 닫지 말라는 운영 기준선으로만 씁니다.

## 2026-12-20 검토: 유효 대역폭과 메모리 계층별 Roofline

NVIDIA Nsight Compute의 계층별 roofline 예시는 DRAM과 L2/L1에서 이동한 바이트를 각각 세어 병목 계층을 분리한다. 최신 모델 co-design 설명 역시 FLOP/byte가 같아도 타일에 맞지 않는 행렬 shape이나 부족한 작업량 때문에 실제 처리율이 달라질 수 있음을 강조한다. [S5][S6]

가상의 decode kernel이 40 GFLOP과 2 GB의 HBM 이동을 요구하고, 실측 유효 ceiling이 200 TFLOP/s와 2 TB/s라고 하자. 계산 하한은 0.2 ms, HBM 이동 하한은 1 ms다. 두 비용이 이상적으로 겹쳐도 1 ms보다 빨라질 수 없다. 반면 실제 4 ms라면 kernel launch, synchronization, cache miss, 작은 batch 등 나머지를 별도 계측해야 한다. 이 예의 수치는 장치 실측값이 아니다.

vLLM의 12월 optimization 문서는 chunked prefill의 token budget과 KV preemption을 노출한다. Roofline은 개별 kernel의 물리적 상한을 설명하고, scheduling/queue 및 KV 재계산은 별도의 시간 항목으로 계측한다. [S3]
