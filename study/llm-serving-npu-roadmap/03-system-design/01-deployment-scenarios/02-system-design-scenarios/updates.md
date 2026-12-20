---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: long-context와 on-device 요구를 현재 구현에 매핑

- [설계 예시] 긴 문맥 cloud 서비스는 먼저 prompt 길이별 TTFT/TPOT와 KV head/sequence별 memory budget을 계산한다. TP에서 KV 복제가 생기는 모델은 DCP로 그 복제를 줄이는 후보와 PCP로 prefill 계산을 나누는 후보를 비교한다. P/D를 독립 확장할 때는 KV 전송·network topology·connector 지원을 별도로 검증하고 prefix reuse를 라우팅에 반영한다. [S7][S1][S8]
- edge 서비스는 Windows ML catalog 또는 BYO EP를 선택하고, QNN plugin 및 Ryzen AI OGA와 OpenVINO GenAI의 장치·model artifact 호환을 확인한다. target 장치에서 offline cold start, 최초/반복 실행, EP partition·fallback, 메모리 및 전력을 측정해 운영 조건을 만족하는 경로를 고른다. [S9][S10][S3][S5][S11]
- 공통 수용 조건은 peak memory, 오류·usable response율, latency percentile 및 SLO goodput이다. 한 최적화를 켤 때 같은 모델 정밀도와 평가셋, arrival rate, 입력/출력 길이를 유지한다. 회귀 시 이전 artifact/설정으로 복귀 가능한 배포 계약까지 설계에 포함한다. [S12][S13]
