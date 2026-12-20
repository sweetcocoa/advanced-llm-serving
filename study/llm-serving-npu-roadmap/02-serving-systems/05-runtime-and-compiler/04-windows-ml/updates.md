---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: Windows ML 2.x의 버전·설치·등록·배포 계약

- Microsoft의 version table에서 2026-12-01 공개된 Windows ML 2.6.93은 ONNX Runtime 1.30.1을 제공한다. EP는 catalog의 개별 버전·Windows/driver/hardware 조건을 갖는다. Windows ML과 ORT 버전을 별도로 기록한다. [S5][S3]
- EnsureReadyAsync()는 provider를 사용할 준비를 하는 호출이다. EnsureAndRegisterCertifiedAsync()는 호환 인증 EP를 준비하고 등록한다. 이후 session 구성에서 device를 선택하고 graph partition 및 profile을 확인한다. [S2]
- [실습] 최초 설치·다운로드 포함 run과 provider 준비 후 session creation 및 steady inference를 분리한다. framework-dependent/self-contained 앱 배포와 catalog EP 획득은 서로 다른 결정이다. 오프라인이나 엄격한 버전 고정은 BYO EP의 호환성 검증을 포함한다. [S6][S4]
