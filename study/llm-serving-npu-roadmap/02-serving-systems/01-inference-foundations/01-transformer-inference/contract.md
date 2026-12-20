---
id: "transformer-inference"
---

# 학습 계약

## 학습 범위

Transformer forward의 projection, attention, FFN, prefill·decode 비용을 서비스 지연과 자원 요구로 연결한다.

## 학습 목표

- `prefill`과 `decode`를 서로 다른 비용 구조로 설명할 수 있다.
- self-attention을 설명할 때 `QKV projection`, `output projection`, `FFN`, `KV cache`를 함께 묶어 말할 수 있다.
- 더 긴 문맥, 더 많은 head, 더 큰 hidden/FFN이 어떤 품질 이득을 주고 어떤 비용을 늘리는지 서비스 관점에서 비교할 수 있다.
- "느리다"는 불만을 TTFT 문제와 TPOT 문제로 분리해 진단 순서를 세울 수 있다.
