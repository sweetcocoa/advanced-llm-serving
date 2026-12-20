---
reviewed_at: "2026-12-18"
---

# 기술 업데이트

## Part 8. 2026년 11~12월: 반복 예산의 효율을 높이는 네 방향

**학습자:** 이제 반복 횟수를 더 늘리는 것보다, 반복 한 번의 의미를 바꾸는 연구가 중요해 보이는데요.

**교수자:** 최근 연구를 읽을 때는 다음 네 가지 질문을 나눠 보면 좋습니다.

| 질문 | 최근 제안 | 증거의 범위 |
| --- | --- | --- |
| 확정하기 전에 무엇을 더 계산할까? | dLoop [S14]: 같은 부분 마스킹 sequence에서 공유 중간층을 반복 | 수학·코딩 과제에서 loop 비용을 보정한 생성 효율과 정확도 |
| 깊은 계산의 이득을 얕은 계산에도 옮길까? | Preference write-back [S15]: 여러 loop로 만든 continuation을 이용해 공유 block을 한 번 실행하는 학습으로 전달 | OLMo-2-1B를 retrofit한 실험이며 모든 학습 조건에서의 우위는 아님 |
| 반복 상태가 급격하게 변하지 않게 할까? | RLT [S16]: 현재 state와 prediction을 보간하는 feedback | 조건부 이론적 bound와 연구 모델에서의 norm, perplexity, perturbation 평가 |
| 이전 토큰의 반복 표현을 얼마나 저장할까? | Looped CED [S17]: global KV를 만드는 encoder 반복과 마지막 round KV 공유 | 작은 모델의 품질 검증과 대형 모델 설정의 별도 serving 평가 |

**학습자:** dLoop에서 step이 줄고, Looped CED에서 캐시가 작아졌다면 서로 같은 성능 개선인가요?

**교수자:** dLoop는 token commitment 이전에 latent를 정제해 바깥 denoising step을 줄이는 방향입니다. Looped CED는 깊이를 늘리면서 과거 토큰에 대해 보존할 KV의 수를 줄이는 방향입니다. Write-back은 더 깊은 계산에서 얻은 신호를 학습으로 되돌리는 것이고, RLT는 반복 전이를 안정화하는 것입니다. 어느 방법도 반복 수 증가, state 안정성, 정확도, 처리량 사이에 보편적인 등식을 만들지는 않습니다.

12월 18일 기준으로 이 논문들은 새로운 설계의 실험적 근거입니다. 동일한 training FLOPs, 출력 품질 기준, 실제 지연·메모리 조건을 맞추기 전에는 서로의 수치로 순위를 내리지 않습니다.

## 기준일 당시 연구 및 구현 확인 항목

- LoopMDM에서 denoising step과 recurrent depth가 동일하지 않은 두 계산축임을 설명할 수 있다.
- 2026년 scale-up 결과가 무엇을 입증했고 무엇을 아직 입증하지 못했는지 말할 수 있다.
