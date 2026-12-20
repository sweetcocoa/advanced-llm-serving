---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: KV 전달 경로와 배포 조건

현재 vLLM 문서는 P/D 분리를 TTFT와 ITL의 독립적 조정 및 tail ITL 관리에 초점을 두며, 기능 자체의 처리량 개선을 보장하지 않는다. [S1] NIXL/Mooncake와 같은 KV connector를 사용할 수 있지만, 모델·parallel layout·디바이스·전송 backend의 호환성을 확인해야 한다. TensorRT-LLM 1.4.0rc7 문서는 전송과 다른 요청의 계산을 overlap할 수 있는 경로 및 다른 병렬 전략 간 cache layout 처리를 설명한다. [S2]

**교수자:** GPU 사이 링크 bandwidth가 높다고 해도 cache를 모두 옮기는 유효 속도가 같지는 않습니다. 예를 들어 전송할 논리 payload가 2 GiB이고 실측 유효 처리량이 20 GiB/s라면 전송 시간 하한은 100 ms입니다. queue, packing, 등록, synchronization, receiver가 읽을 수 있게 되는 시점은 별도입니다(가상 예시). Overlap 가능한 독립 요청이 많을 때는 전체 engine 처리량과 개별 request의 handoff 대기 시간도 다를 수 있습니다.

최신 비교는 aggregated + chunked prefill, P/D 분리, P/D 분리 + cache-aware routing을 같은 전체 GPU 예산과 요청 분포에서 비교한다. [S7][S8] TTFT/ITL tail, KV 전달 실패·대기, prefix hit, P/D busy time을 나눠 기록한다. Open source connector의 사용 가능성과 실제 안정성은 버전을 고정하고 검증한다. [S1][S2]
