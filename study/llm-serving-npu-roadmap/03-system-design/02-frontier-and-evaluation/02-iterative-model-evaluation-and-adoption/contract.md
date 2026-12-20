---
id: "iterative-model-evaluation-and-adoption"
---

# 학습 계약

## 학습 범위

반복 생성 모델의 품질, trajectory, 계산량, 지연 SLO와 근거 수준을 비교해 채택 여부를 판단한다.

## 학습 목표

- 논문의 주장을 objective, architecture, sampler/exit, runtime으로 분류할 수 있다.
- AR, diffusion, recurrent-depth 모델을 비교하는 공정한 benchmark matrix를 설계할 수 있다.
- Commitment, rollback, halting을 재현할 trajectory log schema를 정의할 수 있다.
- 품질, 계산량, latency SLO를 하나의 채택 기준으로 결합할 수 있다.
- 이론적 compute 절감과 실제 serving speedup을 구분할 수 있다.
- 연구 결과의 evidence level에 맞춰 도입·파일럿·보류 결정을 내릴 수 있다.
