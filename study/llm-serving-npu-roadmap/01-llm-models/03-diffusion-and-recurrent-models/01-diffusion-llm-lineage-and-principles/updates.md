---
reviewed_at: "2026-12-18"
---

# 기술 업데이트

## Part 8. 2026년 12월, 규모와 interface가 동시에 문제다

**교수자:** iLLaDA는 fully bidirectional masked diffusion을 12T token pretraining까지 확장했습니다 [S12]. LLaDA MoE v2는 30B-A3B 모델을 23.5T token으로 학습하며 MoE diffusion의 compute allocation과 expert scaling을 분석했습니다 [S14]. 다만 다른 AR 모델과의 benchmark는 동일 데이터·동일 compute 통제 실험이 아니므로 architecture 우열로 단정하지 않습니다.

**학습자:** 규모가 해결돼도 prompt를 받아 답하는 interface에는 문제가 남습니까?

**교수자:** 그렇습니다. native dLLM pretraining이 prompt와 continuation을 함께 무작위로 오염시키면, 실제 호출처럼 clean prompt에서 unknown suffix를 생성하는 조건과 어긋납니다. Prefix-Conditioned Diffusion은 prefix를 보존하고 AR supervision을, suffix에는 diffusion supervision을 적용합니다. 9월 개정판은 WSD 전환의 stable stage에서 이 방법을 평가하고 동일 decay stage 이후에도 이득이 남는 결과를 보고했습니다. clean prefix의 이득을 모든 dLLM 학습 설정에 그대로 적용할 수 있다고 해석하지는 않습니다. [S16]

마지막으로 score parameterization도 끝난 문제가 아닙니다. Mean-to-Score는 SEDD의 unconstrained score ratio가 어떤 clean-token posterior에서도 나올 수 없는 값이 될 수 있음을 분석하고, posterior mean에서 score로 가는 유효한 mapping을 제안했습니다 [S17]. 최신 연구가 많다는 사실은 성숙의 증거이면서, 아직 objective와 sampler의 표준형이 정해지지 않았다는 증거이기도 합니다.

**학습자:** 11월에 나온 연구에서는 block diffusion도 거의 왼쪽에서 오른쪽으로 생성한다고 하던데요. 결국 AR과 같다는 뜻인가요?

**교수자:** block 사이 순서와 block 안 token 확정 순서를 나눠야 합니다. Sarkar 등의 연구는 동일 크기 block을 순서대로 확정하면 block 내부를 무작위로 채워도 전체 위치와 확정 순서의 상관이 높아지는 점을 분석했습니다. 예를 들어 256개 위치를 64개씩 순차 block으로 나누면 내부가 무작위일 때도 기대 global Spearman 상관은 약 0.9375입니다. LLaDA-8B-Instruct의 두 schedule을 분석한 결과이며, 품질이나 추론 속도 비교는 수행하지 않았습니다. [S22]

**학습자:** 처음에 배운 continuous diffusion의 embedding 문제는 어떻게 발전했나요?

**교수자:** 11월 개정된 LDLM 연구는 미리 학습된 LM의 표현을 변환하는 encoder, latent denoiser, token decoder를 공동 학습합니다. 단순히 잘 복원되는 표현을 얻는 것만으로는 denoising에 적합한 latent가 되지 않아서 warmup, timestep sampling, decoder 입력 noise 등을 사용했습니다. OpenWebText와 LM1B 결과는 공동 표현 학습의 가능성을 보여 주지만 instruction-tuned 대규모 모델의 우위를 검증한 것은 아닙니다. [S23]

**학습자:** AR teacher의 다음-token 분포를 그대로 diffusion student에 가르치면 되지 않을까요?

**교수자:** Student는 오른쪽의 이미 드러난 token도 조건으로 쓰지만, AR teacher의 next-token 예측은 왼쪽 prefix만 조건으로 씁니다. 12월의 CrossDLM은 AR teacher의 sequence-level 확률을 이용해 관찰된 양쪽 문맥을 조건으로 삼고, 아직 모르는 token은 주변화하는 teacher target을 근사합니다. Student가 생성한 완성 후보를 이용해 모델당 약 0.10B rollout token으로 전환을 실험했습니다. 이 수치는 teacher scoring과 추가 학습 전체의 FLOPs가 아니라 생성한 rollout token 수입니다. [S24]

한편 Suppress-Release Decoding(SRD)은 학습을 바꾸지 않고 현재 확정된 prefix에서 멀리 떨어진 위치의 confidence를 초기에 낮추고 후반에는 완화합니다. LLaDA와 Dream의 open-ended generation에서 너무 이른 EOS 확정과 block 방식의 장황한 반복을 줄이는 결과를 보고했습니다. 이것은 길이 설정과 확정 정책이 만드는 오류의 사례이지 모든 diffusion 모델의 종료 문제를 해결한 것은 아닙니다. [S25]

## 기준일 당시 연구 및 구현 확인 항목

- 2026년 최신 논문을 모델 규모, objective, sampler, serving interface 문제로 나눠 읽을 수 있다.
