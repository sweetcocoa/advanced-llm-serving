---
id: "memory-bandwidth-latency"
---

# 학습 계약

## 학습 범위

연산량, 데이터 이동량, 유효 계산·대역폭과 Roofline을 이용한 inference 병목 판별을 다룬다.

## 학습 목표

- `FLOPs / Effective Compute`와 `Bytes Moved / Effective Bandwidth`를 같이 적는 이유를 설명할 수 있다.
- Roofline을 `이제 compute 최적화를 멈추고 bytes moved를 다시 볼 때인가`를 판단하는 도구로 사용할 수 있다.
- `prefill`과 `decode`를 입문 개념이 아니라 서로 다른 진단 조건으로 구분할 수 있다.
- 모델 축소나 커널 튜닝 효과가 작을 때, 어떤 신호가 bandwidth 쪽 재점검을 요구하는지 사례로 설명할 수 있다.
