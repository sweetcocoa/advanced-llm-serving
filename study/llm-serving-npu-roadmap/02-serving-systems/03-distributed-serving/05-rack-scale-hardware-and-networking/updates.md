---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: Vera Rubin의 scale-up과 scale-out을 분리한다

기존 GB300 NVL72 사례는 해당 세대의 참고 시스템으로 유지한다. 2026년 12월 NVIDIA의 Vera-Rubin NVL72 시스템 가이드는 72 GPU가 NVLink 6의 한 rack-scale domain을 구성하며, rack 간 collective나 데이터 이동은 ConnectX-9 기반 GPU scale-out fabric을 사용하는 참조 구조를 설명한다. North/south 및 관리 network는 학습·추론 데이터 전송 plane과 별도로 취급한다. [S7][S8]

예를 들어 TP/DCP에서 레이어별 collective가 반복되는 그룹은 같은 고속 domain 안에서 먼저 평가하고, P/D 사이 KV 전송은 실제 랙 간 route에서 유효 bandwidth, tail과 register/synchronization 비용을 계측한다. EP에서 요청의 token routing이 특정 rack으로 몰리는 경우에는 link 전체 용량뿐 아니라 rail별 불균형을 본다. 이 배치는 토폴로지를 출발점으로 한 검증 가설이며 모든 workload의 최적 placement를 보장하지 않는다.

새 rack이나 firmware 적용 전후에는 실제 inventory와 NCCL topology를 수집하고 single-tray, partial-rack, full-rack collective를 따로 비교한다. [S7] 모델별 KV layout 전송 호환성까지 확인한 후 SLO goodput과 facility 전력, cooling 요구를 연결한다. [S9]
