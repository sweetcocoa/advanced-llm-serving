---
reviewed_at: "2026-12-18"
---

# 기술 업데이트

## 코드에서 만나는 이름들

| 이름 | 역할 | 확인할 조건 |
| --- | --- | --- |
| PyTorch SDPA | 표준 scaled dot-product attention API. 입력과 환경에 맞는 구현을 선택 | mask, dtype, head dimension, 사용 가능한 커널 [S6] |
| FlexAttention | 점수 변경 함수와 BlockMask를 전달할 수 있는 PyTorch API | 고정 창처럼 통째로 건너뛸 블록을 표현할 수 있는지, 컴파일 비용 [S7] |
| FlashInfer | paged KV 등을 읽는 prefill·decode 커널을 제공하는 서빙 라이브러리 | 요청 길이 분포, KV 레이아웃, prefill·decode 경로 [S5] |
| vLLM attention backend | 커널과 캐시 레이아웃을 모델 요청에 연결하는 엔진 경로 | 장치, dtype, KV block size, head dimension과 기능 지원표 [S8] |

**학습자:** FlexAttention으로 sliding window를 만들면 길이 증가에 따라 계산량도 바로 줄어드나요?

**교수자:** 점수 변경 함수에서 창 밖 점수만 가리는 것과 BlockMask로 빈 블록을 건너뛰는 것은 실행 경로가 다릅니다. 창 경계에 걸친 블록은 내부 원소를 추가로 가려야 합니다. 설정한 마스크를 먼저 짧은 입력으로 검증하고, 실제로 건너뛴 블록과 실행 시간을 확인하세요. [S7]

**학습자:** 최신 FA4가 있으면 vLLM에서도 모든 layer에 FA4를 지정하는 게 좋습니까?

**교수자:** 아닙니다. 12월 vLLM 0.35.0 문서는 일반 MHA/GQA의 자동 선택에서 Blackwell은 FlashInfer, Ampere/Hopper는 FlashAttention을 먼저 검사한다고 설명합니다. `FLASH_ATTN`이 선택돼도 GPU와 shape에 따라 FA2/3/4가 달라집니다. MLA는 prefill과 decode backend를 별도로 선택하고 sparse MLA는 KV dtype과 query head 수에도 의존합니다. [S8]

**교수자:** multimodal prefix처럼 bidirectional image attention과 causal text attention이 섞이면 Hopper의 `TRITON_FLASH_ATTN`, Blackwell의 `TRITON_FLASHINFER` 같은 composite backend가 같은 KV cache를 공유하면서 요청 상태에 따라 자식 커널을 고릅니다. 즉 backend 이름 하나가 모든 step에서 같은 커널을 뜻하지 않습니다. 강제 지정이 호환되지 않으면 시작 시 오류가 날 수 있으니 실제 mask, KV layout, dtype, backend 로그를 함께 확인하세요. [S8]
