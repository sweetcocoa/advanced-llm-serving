---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: weight·activation·KV precision을 따로 기록하기

- [문서 사실] vLLM의 양자화 지원표는 INT4·INT8·FP8 등 표기만으로 실행 가능 여부를 정하지 않는다. weight/activation 형식, GPU architecture, kernel backend가 함께 맞아야 한다. weight-only와 quantized activation 경로를 구분하고 KV cache의 dtype과 scale은 별도로 선택한다. [S1][S5]
- [계산 예시] 8B W4A16 모델의 순수 weight는 약 4 GB다. group size 32마다 FP16 scale 하나를 둔다면 scale만 추가로 약 0.5 GB(8B ÷ 32 × 2 byte)가 든다. zero-point, alignment, 높은 정밀도로 남긴 layer 및 KV/activation workspace는 별도다. NNCF의 INT4 weight compression도 ratio, group size, backup precision을 명시한다. [S6][S7]
- [실습] 같은 prompt/output 길이, batch, KV dtype, 모델 품질 평가셋을 고정하고 BF16·8-bit·4-bit의 peak memory와 TTFT/TPOT를 비교한다. 지원되지 않는 kernel은 dequantization 또는 fallback 비용을 따로 관측한다. [S2][S4]
