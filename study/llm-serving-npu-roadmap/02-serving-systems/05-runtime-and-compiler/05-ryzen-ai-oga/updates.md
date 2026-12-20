---
reviewed_at: "2026-12-18"
---

# 기술 업데이트

## Part 1. 실행 모드보다 먼저 artifact의 계약을 읽는다

**교수자:** Ryzen AI OGA에서 가장 위험한 문장은 "hybrid니까 적당히 GPU와 NPU가 나눠서 돈다"입니다. 1.7.1의 모델 준비 절차는 `model_generate --hybrid`가 만드는 artifact를 NPU prefill phase와 GPU token phase의 조합으로 설명합니다. [S1]

**학습자:** 기존에 흔히 듣던 GPU prefill, NPU decode와 반대네요.

**교수자:** 그렇습니다. 그래서 하드웨어에 대한 일반 직관으로 vendor runtime의 실제 partition을 추정하면 안 됩니다. 이 경로에서는 긴 prompt를 처리하는 prefill이 NPU에 있고, 이후 반복 token generation이 iGPU에 있습니다. [S1]

```mermaid
flowchart LR
    A["CPU\n입력·세션 준비"] --> B["NPU\nprefill phase"]
    B --> C["한 번의 phase handoff\nstate·동기화"]
    C --> D["iGPU\ntoken generation phase"]
    D --> E["CPU\n스트리밍·후처리"]
```

**학습자:** NPU-only는 같은 artifact에서 GPU만 끄는 방식인가요?

**교수자:** 그렇게 보면 안 됩니다. 1.7.1 준비 절차부터 `--hybrid`와 `--npu`가 갈리고, NPU-only에는 Full Fusion, Token Fusion 등 별도 최적화 형태가 있습니다. NPU-only는 prefill과 decode를 NPU에서 수행합니다. [S1] [S3]

| 실행 모드 | prefill | token generation/decode | 먼저 확인할 것 |
| --- | --- | --- | --- |
| Ryzen AI 1.7.1 hybrid | NPU [S1] | iGPU [S1] | `--hybrid`로 만든 artifact와 해당 runtime 버전 |
| NPU-only | NPU [S1] | NPU [S1] | 지원 모델, Token Fusion/Full Fusion, context 한도 [S3] |
| GPU-only | 해당 OGA hybrid artifact가 아니라 별도 GPU 경로 [S2] | GPU [S2] | runtime과 모델 형식을 혼동하지 않았는지 |

## Part 4. 버전은 설치 정보가 아니라 배포 계약이다

**학습자:** Ryzen AI를 업데이트하면 이전 모델 폴더를 그대로 쓸 수 있나요?

**교수자:** 확인 없이 쓰면 안 됩니다. 1.9 문서의 변경 사항은 OGA 0.14.0(1.8)에서 0.18.0(1.9)으로 갱신되었다고 밝히며 이전 NPU 모델은 호환되지 않는다고 명시합니다. 다만 같은 문서의 API 호환 절에는 여전히 0.14.0이 남아 있으므로 실제 installer, package와 모델 세트의 버전 조합을 확인해야 합니다. [S3]

```mermaid
flowchart TD
    A["Ryzen AI 버전 선택"] --> B["호환 OGA 버전 확인"]
    B --> C["실행 모드 선택\nhybrid / NPU-only"]
    C --> D["해당 버전용 artifact 준비"]
    D --> E["TTFT·TPS·에너지 검증"]
    E --> F{"runtime 또는 모델 갱신?"}
    F -->|예| G["artifact 재준비·회귀 테스트"]
    F -->|아니오| H["버전 행렬 고정"]
```

**교수자:** 배포 표에는 `Ryzen AI release`, `OGA version`, `model artifact`, `execution mode`, `driver`, `hardware family`가 함께 있어야 합니다. "Ryzen AI에서 된다"는 문장만으로는 재현할 수 없습니다. [S2] [S3]

## 기준일 당시 연구 및 구현 확인 항목

- Ryzen AI 1.7.1 hybrid의 `NPU prefill + iGPU token generation` 배치를 정확히 설명할 수 있다.
