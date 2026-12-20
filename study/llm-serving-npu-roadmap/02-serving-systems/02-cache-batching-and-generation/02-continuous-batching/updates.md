---
reviewed_at: "2026-03-08"
---

# 기술 업데이트

## 7. 2026년의 엔진은 static batch보다 token-level scheduler에 더 가깝다

**학습자:** 그래서 최신 서빙 엔진이 token-level scheduler에 가깝다는 말이 나오는군요.

**교수자:** 그렇습니다. vLLM은 block 기반 KV 관리와 continuous batching을 함께 설명하는 대표 사례이고 [S1][S2], TensorRT-LLM은 prefix reuse와 disaggregated serving을 별도 기능으로 문서화합니다 [S3][S4]. 공통된 메시지는 하나입니다. 현대 엔진은 "한 번 batch를 짜서 끝내는 장치"가 아니라, 토큰 생성 중에도 admission과 cache lifecycle을 계속 조정하는 실행기라는 것입니다.
