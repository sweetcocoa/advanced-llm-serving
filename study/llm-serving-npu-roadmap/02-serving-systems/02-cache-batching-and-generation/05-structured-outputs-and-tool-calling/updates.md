---
reviewed_at: "2026-12-20"
---

# 기술 업데이트

## 2026-12-20 검토: 호출 의무·문법 활성화·인자 schema를 따로 확인한다

12월 vLLM Tool Calling 문서는 structural-tag parser에서 tool 선택의 의무, envelope 제약, 개별 도구 인자의 schema 제약을 별도 결정한다고 설명한다. [S6] `tool_choice="auto"`는 호출 자체가 필수라는 뜻이 아니며, server의 `--tool-strict-level function` 또는 `parameter`가 strict 미선언 요청에도 제약을 활성화할 수 있다. `parameter`는 개별 도구를 strict로 취급하지만 `function`은 envelope 수준에 집중한다. Parser 및 `VLLM_ENFORCE_STRICT_TOOL_CALLING` 설정에 따른 조건도 확인한다.

또한 텍스트가 같아도 tokenizer token ID가 다를 수 있다. 일부 reasoning/tool parser는 전용 protocol token ID로 경계를 식별하므로, 문자 grammar에 단순히 `<tool_call>`을 넣어도 parser가 기대하는 ID를 얻는다는 보장이 없다. vLLM 문서는 XGrammar의 token-level structural tag와 `return_token_ids=true` 활용을 안내한다. [S5]

운영자는 `호출이 필요한가? -> envelope가 parse 가능한가? -> 해당 tool의 인자 제약이 정확히 적용됐는가? -> 업무 검증 및 권한을 통과했는가?`를 분리한다. `schema-valid rate`, parser 실패, finish reason, 첫 grammar compile 지연 및 tool execution latency를 별도 관측한다. 이는 디버깅용 기준이며 successful parse만으로 업무 결과의 정확성을 판단하지 않는다.
