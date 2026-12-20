---
id: "diffusion-llm-lineage-and-principles"
---

# 학습 계약

## 학습 범위

텍스트 diffusion의 상태 공간, objective와 sampler, 생성 순서 및 AR 모델과의 차이를 다룬다.

## 학습 목표

- AR factorization과 diffusion reverse process를 수식과 실행 순서로 비교할 수 있다.
- continuous text diffusion과 discrete/masked diffusion의 차이를 설명할 수 있다.
- D3PM, Diffusion-LM, SEDD, MDLM, LLaDA, Dream, Block Diffusion의 기여를 시간순으로 연결할 수 있다.
- from-scratch dLLM과 AR-to-block-diffusion conversion의 학습·추론 계약을 비교할 수 있다.
- parallel decoding이 실제 latency 개선을 보장하지 않는 이유를 설명할 수 있다.
- arbitrary-order generation, rollback, infilling의 장점과 token dependency 위험을 함께 설명할 수 있다.
- 새 diffusion 연구를 모델 규모, objective, sampler, serving interface 문제로 나눠 읽을 수 있다.
