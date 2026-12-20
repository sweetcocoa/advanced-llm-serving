---
id: "scheduling-and-admission-control"
---

# 학습 계약

## 학습 범위

요청 수용과 실행 순서, token backlog, 공정성, 과부하 및 재시도 정책을 다룬다.

## 학습 목표

- scheduler와 admission control이 각각 무엇을 결정하는지 설명할 수 있다.
- request count보다 token backlog와 active decode 상태가 왜 더 중요한 진단 단위가 되는지 설명할 수 있다. `실무적 추론`
- 짧은 요청 위주 정책이 왜 tenant starvation을 만들 수 있는지 사례로 설명할 수 있다. `실무적 추론`
- 동일한 `retry-after` 값이 왜 synchronized retry를 부를 수 있는지 설명할 수 있다. `실무적 추론`
- prefill/decode 분리가 scheduler 논의를 다른 비교 축으로 옮긴다는 점을 설명할 수 있다.
