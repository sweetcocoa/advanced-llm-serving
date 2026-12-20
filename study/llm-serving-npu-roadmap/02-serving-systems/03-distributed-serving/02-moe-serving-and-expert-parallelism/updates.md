---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: EP load balancing의 통신과 복제 비용

현재 vLLM EP 문서는 EPLB가 forward마다 expert load 통계를 수집해 주기적으로 expert 배치를 조정하며, redundant expert를 추가할 때 GPU 메모리를 요구한다고 설명한다. [S4] MoE의 dispatch/compute/combine 경로와 router 분포 외에도 통신 backend와 재배치 주기를 비교해야 한다. 일부 DeepEP backend는 분리형 prefill 또는 decode에 특화된 옵션을 제공하고 혼합 workload에서 동일 이득을 보장하지 않는다. [S4]

학습용 가정으로 MoE layer 24개, expert당 100 MiB의 weight, EP rank 8개일 때 전체 redundant expert를 layer당 8개 추가하면 rank당 평균 추가 weight는 $24\times8\times100/8=2400$ MiB다. 필요한 임시 버퍼, 정렬 및 실제 expert 크기는 별도다. 이 메모리가 KV cache에 주던 budget을 줄일 수 있으므로 balancedness와 TPOT뿐 아니라 수용 가능한 동시 세션 수와 goodput도 비교한다.

최신 PCP 배치에서는 EP rank 그룹이 `DP × PCP × TP`로 확장될 수 있다. [S5] P/D separation, CP 및 EP를 조합할 때 실제 expert rank와 collective domain을 기록하고 router histogram, rank별 대기, 재배치 이벤트를 동시에 검사한다.
