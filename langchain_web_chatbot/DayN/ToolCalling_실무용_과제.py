# %% [markdown]
# - 실습 구성
#
#   | 파트 | 시나리오 | 핵심 개념 |
#   |---|---|---|
#   | Part 0 | 개념 이해 & 환경 설정 | Tool Calling 동작 흐름, 메시지 구조 |
#   | 시나리오 1 | 쇼핑몰 고객상담 챗봇 | 도구 스키마 정의, 호출 → 실행 → 응답 사이클, `tool_choice` |
#   | 시나리오 2 | 사내 회의실 예약 비서 | 파라미터 추출, Strict 모드, 병렬 호출, 에러 처리, 사람 승인 |
#   | 시나리오 3 | 매출 분석 리포트 에이전트 | 멀티스텝 에이전트 루프, 도구 체이닝, 안전장치, 실행 추적 |

# %% [markdown]
# - 핵심 용어
#
#   | 용어 | 설명 |
#   |---|---|
#   | `tools` | 모델에게 알려주는 **사용 가능한 도구 목록**. 각 도구는 이름·설명·파라미터 스키마로 구성 |
#   | `name` | 함수 이름. 모델이 호출할 때 이 이름을 사용 |
#   | `description` | **언제, 왜** 이 도구를 써야 하는지에 대한 설명. 모델의 도구 선택 정확도를 좌우하는 가장 중요한 요소 |
#   | `parameters` | 함수 인자를 **JSON Schema** 형식으로 정의 (`type`, `properties`, `required`, `enum` 등) |
#   | `tool_calls` | 모델 응답에 포함되는 **호출 요청 목록**. 한 번에 여러 개가 올 수 있음(병렬 호출) |
#   | `tool_call_id` | 각 호출 요청의 고유 ID. 결과를 돌려줄 때 **반드시 같은 ID로 짝**을 맞춰야 함 |
#   | `role: "tool"` | 함수 실행 결과를 모델에게 돌려주는 메시지 역할 |
#   | `finish_reason` | 응답 종료 이유. `"tool_calls"`면 도구 실행이 필요하다는 뜻 |
#   | `tool_choice` | 도구 사용 정책 (`auto` / `none` / `required` / 특정 함수 강제) |

# %%
# 0. 환경 설정 : 패키지를 설치하고 OpenAI 클라이언트를 준비합니다.
# 실무에서는 Mock 함수 내부만 실제 DB 조회·API 호출로 바꾸면 됩니다.

# 사전 준비: Python 3.9 이상, OpenAI API 키
# %pip install -q openai python-dotenv

import os
import json
from getpass import getpass

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # .env 파일에 OPENAI_API_KEY=sk-... 형태로 저장해 두었다면 자동으로 읽어옵니다.

if not os.getenv("OPENAI_API_KEY"):  # 환경변수에 키가 없으면 직접 입력받습니다. (입력값은 화면에 표시되지 않음)
    os.environ["OPENAI_API_KEY"] = getpass("OpenAI API Key를 입력하세요: ")

client = OpenAI()

MODEL = "gpt-4o-mini"  # Tool Calling을 지원하는 모델이면 무엇이든 사용 가능합니다. (예: gpt-4o-mini, gpt-4.1-mini, gpt-4o ...)


def pretty(obj):
    """한글이 깨지지 않도록 JSON을 보기 좋게 출력하는 헬퍼"""
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(exclude_none=True)
    print(json.dumps(obj, ensure_ascii=False, indent=2))
print("설정 완료! 사용 모델:", MODEL)

# 연결 테스트 (도구 없이 일반 대화)
resp = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "한 문장으로 자기소개 해줘."}],
)
print(resp.choices[0].message.content)

# %%
# 시나리오 1. 쇼핑몰 고객상담 챗봇 — 주문 조회 & 반품 정책 안내
    # 온라인 쇼핑몰 '캠퍼스몰' 고객센터에는 "제 주문 어디쯤 왔어요?", "이거 반품 되나요?" 같은 문의가 하루 수백 건씩 들어옵니다.
    # 상담원은 매번 주문 시스템을 열어 조회하고 반품 규정을 찾아 답변합니다.

# 1-1. 백엔드 준비: 가상 데이터(딕셔너리)와 실제 함수 / 실무라면 주문 DB나 ERP API를 조회
ORDERS = { # 가상 주문 DB
    "ORD-1001": {
        "customer": "김민수", "product": "무선 이어폰 Pro", "category": "전자기기",
        "status": "배송중", "order_date": "2026-10-05",
        "courier": "한진택배", "tracking_no": "5012-3344-7788",
        "expected_delivery": "2026-10-09",
    },
    "ORD-1002": {
        "customer": "이지은", "product": "린넨 셔츠 (M)", "category": "의류",
        "status": "배송완료", "order_date": "2026-09-28",
        "courier": "CJ대한통운", "tracking_no": "6201-1100-2233",
        "delivered_date": "2026-10-01",
    },
    "ORD-1003": {
        "customer": "박서준", "product": "유기농 견과류 세트", "category": "식품",
        "status": "결제완료", "order_date": "2026-10-07",
        "expected_delivery": "2026-10-10",
    },
}

RETURN_POLICIES = { # 카테고리별 반품 정책
    "전자기기": {"period_days": 7,  "condition": "미개봉 상태에 한해 가능",
                 "shipping_fee": "단순변심 시 왕복 배송비 6,000원 고객 부담"},
    "의류":     {"period_days": 14, "condition": "택 제거 전, 착용 흔적이 없을 것",
                 "shipping_fee": "단순변심 시 왕복 배송비 5,000원 고객 부담"},
    "식품":     {"period_days": 0,  "condition": "단순변심 반품 불가 (상품 하자 시 수령 후 24시간 이내 접수)",
                 "shipping_fee": "상품 하자 시 무료"},
}


def get_order_status(order_id: str) -> dict:
    """주문번호로 주문 상태와 배송 정보를 조회한다."""
    order_id = order_id.strip().upper()
    order = ORDERS.get(order_id)
    if order is None:
        return {"found": False, "message": f"주문번호 {order_id}에 해당하는 주문이 없습니다."}
    return {"found": True, "order_id": order_id, **order}


def get_return_policy(category: str) -> dict:
    """상품 카테고리별 반품/교환 정책을 조회한다."""
    policy = RETURN_POLICIES.get(category)
    if policy is None:
        return {"found": False, "message": f"'{category}' 카테고리의 정책이 없습니다."}
    return {"found": True, "category": category, **policy}


pretty(get_order_status("ord-1001")) # 함수 단독 테스트 (LLM 없이도 잘 동작해야 함)
pretty(get_return_policy("의류"))

# %%
# 1-2. 도구 명세(Tool Schema) 작성 : "모델을 위한 API 문서"
    # 모델은 우리 파이썬 코드를 볼 수 없습니다. 오직 도구 명세만 보고 어떤 도구를 언제 쓸지 판단합니다.

cs_tools = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": (
                "주문번호로 주문 상태, 상품명, 카테고리, 택배사, 송장번호, 도착 예정일을 조회한다. "
                "고객이 배송 현황, 주문 상태, 도착 시점을 물어볼 때 사용한다."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "주문번호. 'ORD-'로 시작하는 형식 (예: ORD-1001)",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_return_policy",
            "description": (
                "상품 카테고리별 반품/교환 가능 기간, 조건, 배송비 정책을 조회한다. "
                "고객이 반품, 교환, 환불 가능 여부를 물어볼 때 사용한다. "
                "카테고리를 모르면 먼저 get_order_status로 주문의 카테고리를 확인한다."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["전자기기", "의류", "식품"],
                        "description": "상품 카테고리",
                    }
                },
                "required": ["category"],
            },
        },
    },
]

CS_SYSTEM_PROMPT = """당신은 온라인 쇼핑몰 '캠퍼스몰'의 친절한 고객상담 챗봇입니다.
- 주문/배송/반품 관련 정보는 반드시 제공된 도구로 조회한 사실만 답변하세요. 추측하지 마세요.
- 고객센터 운영시간: 평일 09:00~18:00 (점심 12:00~13:00), 주말·공휴일 휴무
- 답변은 간결하고 공손하게 3~4문장 이내로 작성하세요."""

# %% [markdown]
# - 좋은 description 작성 요령
#
#   | 항목 | 나쁜 예 | 좋은 예 |
#   |---|---|---|
#   | 도구 설명 | "주문 조회" | "주문번호로 주문 상태·택배사·송장번호·도착 예정일을 조회한다. 고객이 배송 현황이나 주문 상태를 물을 때 사용." |
#   | 파라미터 설명 | "id" | "주문번호. 'ORD-' 로 시작하는 형식 (예: ORD-1001)" |
#   | 값의 범위 | 자유 문자열 | `enum`으로 허용값 고정 → 모델이 엉뚱한 값을 만들지 않음 |

# %%
# 1-3. [Step 1] 모델에 질문 보내기 — 응답 구조 관찰

messages = [ # 모델에게 보내는 질문
    {"role": "system", "content": CS_SYSTEM_PROMPT},
    {"role": "user", "content": "안녕하세요, 주문번호 ORD-1001 지금 어디쯤 왔나요?"},
]

response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    tools=cs_tools,          # 사용 가능한 도구 명세(목록) 전달
)

assistant_msg = response.choices[0].message

print("finish_reason :", response.choices[0].finish_reason)
print("content       :", assistant_msg.content)
print("tool_calls 수 :", len(assistant_msg.tool_calls or []))
print()
for tc in assistant_msg.tool_calls or []:
    print("  id        :", tc.id)
    print("  name      :", tc.function.name)
    print("  arguments :", tc.function.arguments, "  <-- type:", type(tc.function.arguments).__name__)
    # arguments는 문자열(str). 실행하려면 json.loads()로 딕셔너리로 바꿔야 합니다.
# 관찰 포인트
    # finish_reason이 "tool_calls" → 모델이 "답하기 전에 도구 실행이 필요하다" 고 판단했습니다.
    # content는 None → 아직 사용자에게 줄 답변이 없습니다.
    # 모델은 사용자 문장 "주문번호 ORD-1001 지금 어디쯤..." 에서 order_id="ORD-1001"을 스스로 추출했습니다.

# %%
# 1-4. [Step 2] 함수 실행 & 결과를 대화에 추가
# eval()이나 globals()로 함수를 찾으면 모델이 임의의 함수를 실행하게 될 수 있으니 절대 사용하지 마세요.

CS_TOOL_REGISTRY = { # 함수 이름 → 실제 함수 매핑 (허용된 함수만 등록)
    "get_order_status": get_order_status,
    "get_return_policy": get_return_policy,
}

messages.append({ # (1) 모델의 tool_calls 응답을 대화 기록에 먼저 추가
    "role": "assistant",
    "content": assistant_msg.content,
    "tool_calls": [tc.model_dump() for tc in assistant_msg.tool_calls],
})

for tc in assistant_msg.tool_calls: # (2)(3) 각 도구 호출을 실행하고 결과 추가
    func = CS_TOOL_REGISTRY[tc.function.name]
    args = json.loads(tc.function.arguments)         # 문자열 -> dict
    result = func(**args)                            # 실제 함수 실행!

    print(f"실행: {tc.function.name}({args})")
    pretty(result)

    messages.append({
        "role": "tool",
        "tool_call_id": tc.id,                       # 어떤 요청에 대한 결과인지 짝 맞추기
        "content": json.dumps(result, ensure_ascii=False),  # 결과는 문자열로 전달
    })

print("\n현재 대화 기록의 role 순서:", [m["role"] for m in messages])

# %%
# 1-5. [Step 3] 도구 결과를 바탕으로 최종 답변 받기
# 도구 결과가 포함된 messages를 다시 모델에 보내면, 모델이 결과를 읽고 자연어 답변을 만듭니다.

final_response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    tools=cs_tools,
)

print("finish_reason:", final_response.choices[0].finish_reason)
print("-" * 60)
print(final_response.choices[0].message.content)

# %% [markdown]
# - 정리: 하나의 질문에 API 호출이 2번 일어났습니다.
#
#   | 호출 | 입력 | 출력 |
#   |---|---|---|
#   | 1차 | system + user | `tool_calls` (get_order_status 요청) |
#   | (우리 코드) | `tool_calls` | 함수 실행 결과 → `role="tool"` 메시지 |
#   | 2차 | system + user + assistant(tool_calls) + tool(결과) | 최종 자연어 답변 |
#
#   이 *"요청 → 실행 → 결과 전달 → 답변"* 사이클이 Tool Calling의 전부입니다. 이후 실습은 모두 이 사이클의 응용입니다.

# %%
# 1-6. 재사용 가능한 함수(tool_calls가 없을 때까지 사이클을 반복하는 함수)로 묶기
# 실제 서비스에서는 질문에 따라 도구가 필요 없을 수도, 여러 번 필요할 수도 있습니다.

def ask_cs_bot(question: str, max_rounds: int = 5, verbose: bool = True) -> str:
    messages = [
        {"role": "system", "content": CS_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for round_no in range(1, max_rounds + 1):  # 무한 루프 방지를 위해 최대 횟수 제한
        response = client.chat.completions.create(model=MODEL, messages=messages, tools=cs_tools)
        msg = response.choices[0].message

        if not msg.tool_calls:  # 도구 호출이 없으면 = 최종 답변
            return msg.content

        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
        })
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            result = CS_TOOL_REGISTRY[tc.function.name](**args)
            if verbose:
                print(f"  [라운드 {round_no}] {tc.function.name}({args})")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

    return "죄송합니다. 요청을 처리하지 못했습니다. 상담원에게 연결해 드리겠습니다."

test_questions = [
    "ORD-1002로 셔츠 샀는데 사이즈가 안 맞아요. 반품 가능한가요?",  # 도구 2단계 연쇄 호출
    "고객센터 운영시간이 어떻게 되나요?",                         # 도구 불필요 (시스템 프롬프트에 정보 있음)
    "ORD-9999 배송 조회 부탁드려요.",                           # 존재하지 않는 주문
    "식품도 단순변심으로 반품되나요?",                            # 반품 정책만 조회
]

for q in test_questions:
    print("=" * 70)
    print("고객:", q)
    answer = ask_cs_bot(q)
    print("챗봇:", answer)

# 관찰 포인트
    # 운영시간 질문에는 도구를 호출하지 않고 바로 답합니다. → 모델이 도구 사용 여부를 스스로 판단
    # 셔츠 반품 질문은 주문 조회 → (카테고리=의류 확인) → 반품 정책 조회 순서로 2라운드가 진행됩니다.
    # 없는 주문번호는 함수가 found: False를 돌려주고, 모델이 이를 자연스럽게 안내합니다.
    # → 도구 결과에 "실패 이유"를 명확히 담아 주는 것이 좋은 답변의 비결입니다.

# %%
# 1-7. tool_choice로 도구 사용 정책 제어하기
# 같은 질문 "안녕하세요!" 를 4가지 정책으로 보내 비교해 봅시다.

choices = {
    "auto": "auto",
    "none": "none",
    "required": "required",
    "강제(get_return_policy)": {"type": "function", "function": {"name": "get_return_policy"}},
}

for label, choice in choices.items():
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": CS_SYSTEM_PROMPT},
                  {"role": "user", "content": "안녕하세요!"}],
        tools=cs_tools,
        tool_choice=choice,
    )
    m = r.choices[0].message
    if m.tool_calls:
        calls = [f"{tc.function.name}({tc.function.arguments})" for tc in m.tool_calls]
        print(f"[{label:<22}] 도구 호출 → {calls}")
    else:
        print(f"[{label:<22}] 텍스트 답변 → {m.content[:50]}")

# 결과 관찰
# required나 강제 지정은 인사말처럼 도구가 필요 없는 상황에서도 억지로 도구를 호출하게 만듭니다.
# 일반 대화형 서비스는 auto를 기본으로 쓰고, 정해진 데이터 추출 작업에서만 강제 옵션을 쓰세요.

# %% [markdown]
# - `tool_choice`로 도구 사용 정책 제어하기
#
#   | 값 | 동작 | 실무 활용 예 |
#   |---|---|---|
#   | `"auto"` (기본값) | 모델이 도구 사용 여부를 스스로 결정 | 일반 챗봇 |
#   | `"none"` | 도구를 절대 사용하지 않음 | 요약·인사 등 도구가 불필요한 단계 |
#   | `"required"` | 반드시 하나 이상의 도구를 호출 | 분류기, 데이터 추출 파이프라인 |
#   | `{"type": "function", "function": {"name": "..."}}` | 지정한 도구를 강제로 호출 | 특정 양식으로 정보 추출 강제 |

# %%
# 1-8. 연습 문제
# [문제 1] 주문 취소 도구 cancel_order(order_id, reason)를 추가해 보세요.
    # 규칙: status가 "결제완료"인 주문만 취소 가능, 그 외에는 취소 불가 사유를 반환
    # cs_tools, CS_TOOL_REGISTRY에 등록하고 "ORD-1003 취소해 주세요. 단순변심이에요." / "ORD-1001 취소할래요" 로 테스트
# [문제 2] get_return_policy의 description을 "정책 조회"로 짧게 바꾼 뒤, 셔츠 반품 질문의 결과가 어떻게 달라지는지 관찰해 보세요.
# 아래는 문제 1의 예시 답안입니다. 먼저 직접 작성해 본 뒤 비교해 보세요.

# ---- [문제 1] 예시 답안 ----
def cancel_order(order_id: str, reason: str) -> dict:
    order_id = order_id.strip().upper()
    order = ORDERS.get(order_id)
    if order is None:
        return {"success": False, "message": f"주문번호 {order_id}를 찾을 수 없습니다."}
    if order["status"] != "결제완료":
        return {"success": False,
                "message": f"현재 상태가 '{order['status']}'이므로 취소할 수 없습니다. 출고 전(결제완료) 주문만 취소 가능합니다."}
    order["status"] = "취소완료"
    order["cancel_reason"] = reason
    return {"success": True, "order_id": order_id, "message": "주문이 취소되었습니다. 환불은 3영업일 내 처리됩니다."}


cancel_tool = {
    "type": "function",
    "function": {
        "name": "cancel_order",
        "description": "주문을 취소한다. 출고 전(결제완료) 상태의 주문만 취소 가능하다. 고객이 주문 취소를 명확히 요청한 경우에만 사용한다.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "주문번호 (예: ORD-1003)"},
                "reason": {"type": "string", "description": "고객이 밝힌 취소 사유. 언급이 없으면 '미기재'"},
            },
            "required": ["order_id", "reason"],
        },
    },
}

if not any(t["function"]["name"] == "cancel_order" for t in cs_tools):
    cs_tools.append(cancel_tool)
CS_TOOL_REGISTRY["cancel_order"] = cancel_order

for q in ["ORD-1003 취소해 주세요. 단순변심이에요.", "ORD-1001 취소할래요."]:
    print("고객:", q)
    print("챗봇:", ask_cs_bot(q), "\n")

# %%
# 1-8. [문제 2] 풀이 : get_return_policy의 description을 "정책 조회"로 짧게 바꿔서 비교
    # ask_cs_bot은 전역 cs_tools를 쓰므로, 짧은 버전으로 잠깐 바꿔 실행한 뒤 원래대로 되돌림

import copy

short_tools = copy.deepcopy(cs_tools)  # ① 짧은 버전 도구 목록 — 원본 cs_tools는 그대로 둠
for t in short_tools:
    if t["function"]["name"] == "get_return_policy":
        t["function"]["description"] = "정책 조회"

question = "ORD-1002로 셔츠 샀는데 사이즈가 안 맞아요. 반품 가능한가요?"  # 1-6의 셔츠 반품 질문
original_tools = cs_tools
for label, tools in [("원래 description", original_tools), ("짧은 description", short_tools)]:  # ② 같은 질문을 두 버전으로 실행
    cs_tools = tools
    try:
        print(f"[{label}]")
        print("챗봇:", ask_cs_bot(question), "\n")
    finally:
        cs_tools = original_tools  # 다음 셀에 영향이 없도록 원래 목록으로 되돌림

# 관찰 포인트
    # 원래 description에는 "카테고리를 모르면 먼저 get_order_status로 주문의 카테고리를 확인한다"가 있어서 주문 조회 → 반품 정책 순서로 2라운드
    # "정책 조회"로 줄이면 주문 조회를 건너뛰고, 셔츠를 의류로 짐작해 반품 정책만 조회 (3번 실행해 3번 모두 같음)
    # 그래서 짧은 버전은 주문 정보(상품명 등)를 확인하지 않은 채 일반적인 의류 반품 규정만 답함
    # description은 어떤 도구를 쓸지뿐 아니라 어떤 순서로 부를지까지 정함

# %%
# 시나리오 2. 사내 회의실 예약 비서 — 파라미터 추출 · 병렬 호출 · 에러 처리 · 사람 승인
# 배경
# 사내 메신저에 회의실 예약 비서를 붙이려고 합니다. 직원들은 이렇게 말합니다.
    # "내일 오후 3시에 6명 회의할 방 잡아줘"
    # "다음주 월요일 10시 반부터 한 시간, 화상회의 되는 곳 있어?"
# 시나리오 1과 달리 이번에는 "쓰기(Write) 작업" 인 예약이 포함됩니다.
# 조회는 틀려도 다시 물으면 되지만, 예약·취소·결제는 잘못 실행되면 되돌리기 어렵습니다.
# 따라서 정확한 파라미터 추출, 입력 검증, 에러 처리, 사람의 최종 승인이 중요합니다.

# 2-1. 백엔드 준비: 회의실·예약 데이터와 함수
# 실습 재현성을 위해 오늘 날짜를 2026-10-08(목) 로 고정합니다.

from datetime import datetime, timedelta
import re
import copy

TODAY = "2026-10-08"   # 실습용 고정 날짜 (실무에서는 datetime.now() 사용)

ROOMS = {
    "R101": {"name": "소회의실 A", "capacity": 4,  "floor": 1, "equipment": ["TV"]},
    "R102": {"name": "소회의실 B", "capacity": 6,  "floor": 1, "equipment": ["화이트보드"]},
    "R201": {"name": "중회의실",   "capacity": 10, "floor": 2, "equipment": ["빔프로젝터", "화상회의"]},
    "R301": {"name": "대회의실",   "capacity": 20, "floor": 3, "equipment": ["빔프로젝터", "화상회의", "마이크"]},
}

INITIAL_RESERVATIONS = [
    {"id": "RSV-001", "room_id": "R102", "date": "2026-10-09", "start_time": "14:00", "end_time": "16:00", "title": "마케팅 주간회의"},
    {"id": "RSV-002", "room_id": "R201", "date": "2026-10-09", "start_time": "15:00", "end_time": "17:00", "title": "신규 프로젝트 킥오프"},
    {"id": "RSV-003", "room_id": "R101", "date": "2026-10-12", "start_time": "10:00", "end_time": "11:00", "title": "1on1 면담"},
]
RESERVATIONS = copy.deepcopy(INITIAL_RESERVATIONS)


# ---------- 입력 검증 헬퍼 ----------
def _validate_date(date: str):
    try:
        d = datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        raise ValueError(f"날짜 형식이 잘못되었습니다: '{date}' (YYYY-MM-DD 형식 필요)")
    if d < datetime.strptime(TODAY, "%Y-%m-%d"):
        raise ValueError(f"지난 날짜({date})는 예약할 수 없습니다. 오늘은 {TODAY}입니다.")
    if d.weekday() >= 5:
        raise ValueError(f"{date}은(는) 주말입니다. 회의실은 평일에만 운영됩니다.")


def _validate_time_range(start_time: str, end_time: str):
    for t in (start_time, end_time):
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", t):
            raise ValueError(f"시간 형식이 잘못되었습니다: '{t}' (HH:MM 24시간 형식 필요)")
    if start_time >= end_time:
        raise ValueError(f"종료 시간({end_time})이 시작 시간({start_time})보다 늦어야 합니다.")
    if start_time < "08:00" or end_time > "21:00":
        raise ValueError("회의실 운영 시간은 08:00~21:00입니다.")


def _is_overlap(s1, e1, s2, e2) -> bool:
    return s1 < e2 and s2 < e1


# ---------- 도구 함수 ----------
def check_room_availability(date: str, start_time: str, end_time: str, min_capacity=None) -> dict:
    """특정 날짜·시간대에 예약 가능한 회의실 목록을 반환한다."""
    _validate_date(date)
    _validate_time_range(start_time, end_time)

    available = []
    for room_id, room in ROOMS.items():
        if min_capacity and room["capacity"] < min_capacity:
            continue
        busy = any(
            r["room_id"] == room_id and r["date"] == date
            and _is_overlap(start_time, end_time, r["start_time"], r["end_time"])
            for r in RESERVATIONS
        )
        if not busy:
            available.append({"room_id": room_id, **room})

    return {"date": date, "time": f"{start_time}~{end_time}",
            "available_count": len(available), "available_rooms": available}


def book_room(room_id: str, date: str, start_time: str, end_time: str, title: str) -> dict:
    """회의실을 예약한다. (쓰기 작업)"""
    if room_id not in ROOMS:
        raise ValueError(f"존재하지 않는 회의실입니다: {room_id}. 가능한 ID: {list(ROOMS)}")
    _validate_date(date)
    _validate_time_range(start_time, end_time)

    for r in RESERVATIONS:
        if r["room_id"] == room_id and r["date"] == date and \
           _is_overlap(start_time, end_time, r["start_time"], r["end_time"]):
            raise ValueError(
                f"{ROOMS[room_id]['name']}({room_id})은(는) {date} {r['start_time']}~{r['end_time']}에 "
                f"'{r['title']}' 회의로 이미 예약되어 있습니다."
            )

    new_id = f"RSV-{len(RESERVATIONS) + 1:03d}"
    RESERVATIONS.append({"id": new_id, "room_id": room_id, "date": date,
                         "start_time": start_time, "end_time": end_time, "title": title})
    return {"success": True, "reservation_id": new_id, "room": ROOMS[room_id]["name"],
            "date": date, "time": f"{start_time}~{end_time}", "title": title}


# 함수 단독 테스트
pretty(check_room_availability("2026-10-09", "15:00", "16:00", 6))
try:
    book_room("R201", "2026-10-09", "15:30", "16:30", "테스트")
except ValueError as e:
    print("예상된 에러:", e)

# %%
# 2-2. Strict 모드로 도구 명세 작성
# 기본 모드에서도 모델은 대부분 스키마를 잘 따르지만, 가끔 필수 인자를 빠뜨리거나 정의되지 않은 인자를 추가할 수 있습니다.
# "strict": true를 지정하면 모델 출력이 스키마를 반드시 준수하도록 보장됩니다(Structured Outputs).

room_tools = [
    {
        "type": "function",
        "function": {
            "name": "check_room_availability",
            "description": (
                "지정한 날짜와 시간대에 예약 가능한 회의실 목록(이름, 수용인원, 층, 장비)을 조회한다. "
                "예약 전에는 반드시 이 도구로 가용 여부를 먼저 확인한다."
            ),
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "date":       {"type": "string", "description": "날짜, YYYY-MM-DD 형식"},
                    "start_time": {"type": "string", "description": "시작 시간, 24시간 HH:MM 형식 (예: 15:00)"},
                    "end_time":   {"type": "string", "description": "종료 시간, 24시간 HH:MM 형식. 언급이 없으면 시작 후 1시간"},
                    "min_capacity": {
                        "type": ["integer", "null"],
                        "description": "필요한 최소 수용 인원. 인원 언급이 없으면 null",
                    },
                },
                "required": ["date", "start_time", "end_time", "min_capacity"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_room",
            "description": (
                "회의실을 예약한다. 되돌리기 어려운 쓰기 작업이므로, 사용자가 특정 회의실 예약을 "
                "명확히 요청했을 때만 호출한다."
            ),
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "room_id":    {"type": "string", "enum": list(ROOMS.keys()), "description": "회의실 ID"},
                    "date":       {"type": "string", "description": "날짜, YYYY-MM-DD 형식"},
                    "start_time": {"type": "string", "description": "시작 시간, HH:MM"},
                    "end_time":   {"type": "string", "description": "종료 시간, HH:MM"},
                    "title":      {"type": "string", "description": "회의 제목. 언급이 없으면 '회의'"},
                },
                "required": ["room_id", "date", "start_time", "end_time", "title"],
                "additionalProperties": False,
            },
        },
    },
]

ROOM_TOOL_REGISTRY = {
    "check_room_availability": check_room_availability,
    "book_room": book_room,
}

# %% [markdown]
# - Strict 모드 규칙
#
#   | 규칙 | 설명 |
#   |---|---|
#   | `"additionalProperties": false` | 모든 object에 필수 |
#   | 모든 속성을 `required`에 나열 | 선택(optional) 인자도 required에 넣어야 함 |
#   | 선택 인자 표현 | `"type": ["integer", "null"]` 처럼 **null 허용**으로 표현 |

# %%
# 2-3. 시스템 프롬프트에 "오늘 날짜" 주입하기
# 모델은 오늘이 며칠인지 모릅니다. "내일", "다음주 월요일"을 정확한 날짜로 바꾸려면 기준 날짜를 반드시 알려줘야 합니다.
# 요일까지 함께 주면 "다음주 월요일" 같은 계산이 훨씬 정확해집니다.

WEEKDAYS = ["월", "화", "수", "목", "금", "토", "일"]
today_dt = datetime.strptime(TODAY, "%Y-%m-%d")

ROOM_SYSTEM_PROMPT = f"""당신은 사내 회의실 예약 비서입니다.
오늘 날짜: {TODAY} ({WEEKDAYS[today_dt.weekday()]}요일)

[규칙]
1. "내일", "다음주 월요일", "오후 3시" 같은 표현은 오늘 날짜 기준으로 YYYY-MM-DD, HH:MM(24시간)으로 변환하세요.
2. 종료 시간 언급이 없으면 1시간 회의로 간주하세요.
3. 예약 요청을 받으면 먼저 check_room_availability로 확인한 뒤 book_room을 호출하세요.
4. 날짜/시간 등 필수 정보가 불명확하면 추측하지 말고 사용자에게 되물어보세요.
5. 도구가 error를 반환하면 그 이유를 사용자에게 설명하고 대안을 제시하세요.
6. 답변은 간결하게, 회의실은 '이름(ID)' 형식으로 안내하세요."""

print(ROOM_SYSTEM_PROMPT)

# %%
# 2-4. 실험: 자연어 → 파라미터 추출 관찰
# 도구를 실행하지 않고 모델이 어떤 인자를 추출하는지만 확인해 봅니다.

extraction_tests = [
    "내일 오후 3시부터 4시까지 6명 들어갈 방 있어?",
    "다음주 월요일 오전 10시 반에 회의실 필요해요",          # 종료시간·인원 없음
    "다음 주 수요일 점심 먹고 2시부터 두 시간 정도, 15명이요",
    "회의실 좀 잡아줘",                                      # 정보 부족 → 되묻기 기대
]

for q in extraction_tests:
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": ROOM_SYSTEM_PROMPT},
                  {"role": "user", "content": q}],
        tools=room_tools,
    )
    m = r.choices[0].message
    print("요청:", q)
    if m.tool_calls:
        for tc in m.tool_calls:
            print(f"  → {tc.function.name}: {tc.function.arguments}")
    else:
        print(f"  → (도구 호출 없음) {m.content}")
    print()

# 관찰 포인트
    # "오후 3시" → 15:00, "10시 반" → 10:30 처럼 형식이 정확히 변환됩니다.
    # 인원 언급이 없으면 min_capacity: null → Strict 모드의 nullable 선택 인자가 동작합니다.
    # 정보가 부족한 "회의실 좀 잡아줘" 는 도구를 호출하지 않고 되묻습니다 (시스템 프롬프트 규칙 4).

# %%
# 2-5. 안전한 도구 실행기 만들기 — 에러를 "결과"로 돌려주기
# 핵심 패턴: 도구 실행 실패 시 예외를 던지지 말고 {"error": "이유"}를 tool 메시지로 돌려주세요.
# 모델은 에러 내용을 읽고 다른 시간을 제안하거나 사용자에게 되묻는 등 스스로 복구합니다.

def execute_tool_call(tool_call, registry: dict, approval_fn=None, needs_approval: set = frozenset()) -> dict:
    """도구 호출 1건을 안전하게 실행하고, 항상 dict 결과를 반환한다 (예외를 밖으로 던지지 않음)."""
    name = tool_call.function.name

    # 1) 인자 파싱
    try:
        args = json.loads(tool_call.function.arguments or "{}")
    except json.JSONDecodeError:
        return {"error": "도구 인자(JSON) 파싱에 실패했습니다. 올바른 형식으로 다시 호출하세요."}

    # 2) 허용된 도구인지 확인
    if name not in registry:
        return {"error": f"'{name}'은(는) 사용할 수 없는 도구입니다."}

    # 3) 쓰기 작업이면 사람 승인 받기
    if name in needs_approval and approval_fn is not None:
        if not approval_fn(name, args):
            return {"status": "rejected", "message": "사용자가 이 작업의 실행을 승인하지 않았습니다."}

    # 4) 실행 (비즈니스 에러는 모델에게 전달, 내부 에러는 숨김)
    try:
        return registry[name](**args)
    except (ValueError, TypeError) as e:
        return {"error": str(e)}
    except Exception as e:
        print(f"  [내부 오류 로그] {name}: {e!r}")   # 운영 로그에만 남김
        return {"error": "일시적인 시스템 오류가 발생했습니다. 잠시 후 다시 시도해 주세요."}

# %% [markdown]
# - 시나리오 1에서는 `func(**args)`를 그대로 호출했습니다. 하지만 실무에서는 다음 문제가 생길 수 있습니다.
#
#   | 문제 | 그대로 두면 | 해결 |
#   |---|---|---|
#   | `arguments`가 깨진 JSON | `JSONDecodeError`로 프로그램 중단 | 파싱 실패를 에러 결과로 반환 |
#   | 등록되지 않은 함수 이름 | `KeyError` | 레지스트리 확인 후 에러 결과 반환 |
#   | 비즈니스 규칙 위반 (중복 예약 등) | `ValueError`로 중단 | **에러 메시지를 모델에 전달 → 모델이 대안 제시** |
#   | 예상치 못한 내부 오류 | 스택트레이스 노출 | 내부 정보는 숨기고 일반 메시지만 전달 |

# %%
# 2-6. 사람 승인(Human-in-the-loop) 함수
# book_room처럼 실제 변경을 일으키는 도구는 실행 직전에 사람에게 확인받습니다.
    # console_approval: input()으로 직접 y/n 입력 (실제 서비스에서는 메신저의 [승인] 버튼 등으로 대체)
    # auto_approve / auto_reject: 실습 편의를 위한 자동 승인/거절

WRITE_TOOLS = {"book_room"}   # 승인이 필요한 쓰기 도구 목록


def console_approval(name: str, args: dict) -> bool:
    print("\n  ┌─ 승인 요청 ─────────────────────────────")
    print(f"  │ 작업: {name}")
    for k, v in args.items():
        print(f"  │ {k}: {v}")
    print("  └─────────────────────────────────────────")
    return input("  실행할까요? (y/n): ").strip().lower() == "y"


def auto_approve(name, args):
    print(f"  [자동 승인] {name} {args}")
    return True


def auto_reject(name, args):
    print(f"  [자동 거절] {name} {args}")
    return False

# %%
# 2-7. 멀티턴 대화가 가능한 예약 비서
# 실제 메신저처럼 대화 기록(history)을 유지하며 여러 번 주고받을 수 있게 만듭니다.

def room_chat(history: list, user_text: str, approval_fn=auto_approve, max_rounds: int = 6) -> str:
    history.append({"role": "user", "content": user_text})

    for _ in range(max_rounds):
        r = client.chat.completions.create(model=MODEL, messages=history, tools=room_tools)
        msg = r.choices[0].message

        if not msg.tool_calls:
            history.append({"role": "assistant", "content": msg.content})
            return msg.content

        history.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
        })
        print(f"  (이번 응답의 도구 호출 수: {len(msg.tool_calls)})")
        for tc in msg.tool_calls:
            print(f"  → {tc.function.name}({tc.function.arguments})")
            result = execute_tool_call(tc, ROOM_TOOL_REGISTRY, approval_fn, WRITE_TOOLS)
            history.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

    return "요청 처리 단계가 너무 많아 중단했습니다. 요청을 나눠서 다시 말씀해 주세요."


def new_room_session():
    """새 대화 세션 시작 + 예약 데이터 초기화"""
    RESERVATIONS[:] = copy.deepcopy(INITIAL_RESERVATIONS)
    return [{"role": "system", "content": ROOM_SYSTEM_PROMPT}]

# ---- 멀티턴 대화 시나리오 ----
history = new_room_session()

print("직원: 내일 오후 3시부터 4시까지 6명 회의할 방 있어?")
print("비서:", room_chat(history, "내일 오후 3시부터 4시까지 6명 회의할 방 있어?"), "\n")

print("직원: 그럼 거기로 '분기 실적 리뷰'로 예약해줘")
print("비서:", room_chat(history, "그럼 거기로 '분기 실적 리뷰'로 예약해줘"), "\n")

print("현재 예약 목록:")
for r in RESERVATIONS:
    print(" ", r)

# 관찰 포인트
    # 내일(10/9) 15~16시에는 R102, R201이 이미 예약돼 있어 대회의실(R301)만 가능하다고 안내합니다.
    # 두 번째 턴의 "거기로" 를 이전 대화 맥락에서 R301로 해석합니다 → history 유지의 효과
    # book_room은 실행 직전 승인 함수를 거칩니다.
# 직접 승인을 체험하려면 아래 셀처럼 approval_fn=console_approval을 넘겨 보세요. 거절(n)하면 모델이 어떻게 답하는지도 확인해 보세요.

# %%
# 직접 y/n 입력으로 승인 체험 (입력창이 나타납니다)
history = new_room_session()
print("비서:", room_chat(history, "다음주 월요일 오전 11시에 4명, 소회의실 A로 '주간 스크럼' 예약해줘",
                        approval_fn=console_approval))

# %%
# 2-8. 병렬 도구 호출(Parallel Tool Calls)
# 서로 독립적인 조회 여러 건이 필요하면 모델은 한 번의 응답에 tool_calls를 여러 개 담아 보냅니다.
# API 왕복 횟수가 줄어 응답 속도와 비용이 개선됩니다.
# 주의: tool_calls가 N개면 role="tool" 메시지도 반드시 N개, 각각 올바른 tool_call_id로 돌려줘야 합니다.
# 하나라도 빠지면 다음 API 호출에서 400 에러가 발생합니다.

history = new_room_session()
q = "내일, 다음주 월요일, 다음주 화요일 각각 오후 2시~3시에 8명 이상 들어가는 회의실 있는지 한 번에 알려줘"
print("직원:", q)
print("비서:", room_chat(history, q))

# 결과 관찰
# (이번 응답의 도구 호출 수: 3) 처럼 한 번에 3건의 조회가 요청된 것을 확인할 수 있습니다.
# 병렬 호출을 끄고 싶다면(예: 호출 순서가 중요한 경우) 요청에 parallel_tool_calls=False를 지정합니다.

# %%
# 2-9. 에러 복구 실험
# 함수가 {"error": ...}를 돌려줄 때 모델이 어떻게 대응하는지 확인합니다.

error_cases = [
    "내일 오후 3시부터 4시까지 중회의실(R201) '디자인 리뷰'로 바로 예약해줘",   # 이미 예약된 시간 → 대안 제시
    "어제 오후 2시에 회의실 하나 잡아줘. 4명이야",                               # 지난 날짜
    "이번주 토요일 오전 10시에 4명 회의실",                                       # 주말
]

for q in error_cases:
    history = new_room_session()
    print("=" * 70)
    print("직원:", q)
    print("비서:", room_chat(history, q))

# 관찰 포인트
    # 프로그램이 멈추지 않고, 모델이 에러 이유를 사람이 이해하기 쉬운 말로 설명합니다.
    # 중복 예약 건은 모델이 스스로 다른 회의실을 조회해 대안을 제시하기도 합니다.
    # 주말·과거 날짜 같은 규칙은 프롬프트가 아니라 함수 코드에서 검증했다는 점이 중요합니다.
    # 모델은 실수할 수 있으므로 최종 방어선은 항상 코드여야 합니다.

# %%
# 2-10. 연습 문제
# [문제 1] 예약 취소 도구 cancel_reservation(reservation_id)를 추가하세요. 쓰기 작업이므로 WRITE_TOOLS에도 등록해 승인을 받도록 합니다.
#
# [문제 2] check_room_availability에 required_equipment 파라미터(예: "화상회의", nullable)를 추가해
# "내일 10시에 화상회의 되는 방" 요청을 처리해 보세요. Strict 모드 규칙(required 포함, null 허용)을 지켜야 합니다.
#
# [문제 3] parallel_tool_calls=False로 2-8 질문을 다시 실행하고, API 호출 횟수가 어떻게 달라지는지 비교해 보세요.

# %%
# 2-10. [문제 1] 풀이 : 예약 취소 도구 cancel_reservation (쓰기 작업 → 사람 승인)

def cancel_reservation(reservation_id: str) -> dict:  # ① 도구 함수 — 예약 번호로 예약을 찾아 삭제
    """회의실 예약을 취소한다. (쓰기 작업)"""
    reservation_id = reservation_id.strip().upper()
    for r in RESERVATIONS:
        if r["id"] == reservation_id:
            RESERVATIONS.remove(r)
            return {"success": True, "cancelled_id": reservation_id, "room": ROOMS[r["room_id"]]["name"],
                    "date": r["date"], "time": f"{r['start_time']}~{r['end_time']}", "title": r["title"]}
    raise ValueError(f"예약 번호 {reservation_id}을(를) 찾을 수 없습니다. 현재 예약: {[r['id'] for r in RESERVATIONS]}")  # execute_tool_call이 {"error": ...}로 바꿔 모델에 전달


cancel_reservation_tool = {  # ② 도구 명세 — 2-2와 같은 Strict 모드
    "type": "function",
    "function": {
        "name": "cancel_reservation",
        "description": (
            "예약 번호로 회의실 예약을 취소한다. 되돌리기 어려운 쓰기 작업이므로, "
            "사용자가 특정 예약의 취소를 명확히 요청했을 때만 호출한다."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"reservation_id": {"type": "string", "description": "예약 번호 (예: RSV-001)"}},
            "required": ["reservation_id"],
            "additionalProperties": False,
        },
    },
}

if not any(t["function"]["name"] == "cancel_reservation" for t in room_tools):  # ③ 등록 — 셀을 다시 실행해도 중복 등록되지 않게
    room_tools.append(cancel_reservation_tool)
ROOM_TOOL_REGISTRY["cancel_reservation"] = cancel_reservation
WRITE_TOOLS.add("cancel_reservation")  # 쓰기 작업 → 실행 직전 승인

for label, approval in [("승인", auto_approve), ("거절", auto_reject)]:  # ④ 같은 요청을 승인/거절로 각각 실행
    history = new_room_session()
    print(f"[{label}] 직원: RSV-002 예약 취소해줘")
    print("비서:", room_chat(history, "RSV-002 예약 취소해줘", approval_fn=approval))
    print("남은 예약:", [r["id"] for r in RESERVATIONS], "\n")

history = new_room_session()  # ⑤ 없는 예약 번호 → 에러를 결과로 받아 안내
print("직원: RSV-999 예약 취소해줘")
print("비서:", room_chat(history, "RSV-999 예약 취소해줘"))

# 관찰 포인트
    # 승인하면 RSV-002가 지워지고, 거절하면 예약이 그대로 남음 → 쓰기 도구는 WRITE_TOOLS에 넣기만 하면 execute_tool_call이 승인을 받아 줌
    # 없는 예약 번호는 ValueError → {"error": ...}로 전달되고, 비서가 현재 예약 번호를 안내
    # 승인은 실행 직전에 받기 때문에 없는 번호(RSV-999)도 승인 단계를 먼저 거침 → 실무에서는 승인 요청 전에 존재 여부를 먼저 확인
    # 주의: book_room은 새 번호를 len(RESERVATIONS) + 1로 만들어서, 취소로 목록이 줄면 번호가 겹침 (RSV-002 취소 후 예약 → 기존 RSV-003과 같은 번호)
    # 실무에서는 DB의 자동 증가 ID처럼 겹치지 않는 번호를 씀

# %%
# 2-10. [문제 2] 풀이 : check_room_availability에 required_equipment(필요 장비) 추가
    # 원래 함수는 그대로 두고, 그 결과를 장비 조건으로 한 번 더 거르는 함수를 만들어 같은 도구 이름에 연결

EQUIPMENT = sorted({e for room in ROOMS.values() for e in room["equipment"]})  # 회의실에 있는 장비 목록 → enum 값


def check_room_availability_with_equipment(date: str, start_time: str, end_time: str,
                                           min_capacity=None, required_equipment=None) -> dict:  # ① 도구 함수 — 2-1 함수 결과를 장비로 거름
    """특정 날짜·시간대에 예약 가능하고, 필요한 장비가 있는 회의실 목록을 반환한다."""
    result = check_room_availability(date, start_time, end_time, min_capacity)
    if required_equipment:
        rooms = [r for r in result["available_rooms"] if required_equipment in r["equipment"]]
        result = {**result, "required_equipment": required_equipment,
                  "available_count": len(rooms), "available_rooms": rooms}
    return result


check_spec = next(t for t in room_tools if t["function"]["name"] == "check_room_availability")["function"]  # ② 도구 명세 수정
check_spec["parameters"]["properties"]["required_equipment"] = {
    "type": ["string", "null"],  # 선택 인자 → null 허용
    "enum": EQUIPMENT + [None],
    "description": "필요한 장비. 장비 언급이 없으면 null",
}
if "required_equipment" not in check_spec["parameters"]["required"]:
    check_spec["parameters"]["required"].append("required_equipment")  # Strict 모드: 선택 인자도 required에 나열
ROOM_TOOL_REGISTRY["check_room_availability"] = check_room_availability_with_equipment  # 도구 이름은 그대로, 실행 함수만 교체

for q in ["내일 10시에 화상회의 되는 방 있어?", "내일 오후 3시에 화상회의 되는 방 있어?"]:  # ③ 같은 장비 조건, 시간만 다르게
    history = new_room_session()
    print("직원:", q)
    print("비서:", room_chat(history, q, approval_fn=auto_reject), "\n")  # 조회 질문이라 예약(쓰기)은 승인하지 않음

# 관찰 포인트
    # "화상회의 되는 방"에서 모델이 required_equipment="화상회의"를 뽑아 도구에 전달
    # 10시는 R201·R301 모두 가능, 오후 3시는 R201이 기존 예약(15~17시)과 겹쳐 R301만 남음
    # required_equipment가 null이면 2-1의 원래 함수 결과를 그대로 돌려줌
    # 조회만 물었는데 book_room까지 부르는 경우가 가끔 있음 (자동 승인으로 실행했을 때 실제로 예약됨) → 그래서 이 셀은 auto_reject로 실행

# %%
# 2-10. [문제 3] 풀이 : parallel_tool_calls=False로 2-8 질문 다시 실행 → API 호출 횟수 비교
    # room_chat은 호출 횟수를 세지 않아서, 같은 흐름에 횟수·토큰 집계와 parallel_tool_calls 옵션만 더한 함수로 비교

def count_room_chat(question: str, parallel_tool_calls: bool, max_rounds: int = 8) -> dict:  # ① room_chat과 같은 루프 + 집계
    history = new_room_session()
    history.append({"role": "user", "content": question})
    api_calls, tokens = 0, 0

    for _ in range(max_rounds):
        r = client.chat.completions.create(model=MODEL, messages=history, tools=room_tools,
                                           parallel_tool_calls=parallel_tool_calls)  # False면 응답 하나에 도구 호출 1건만
        api_calls += 1
        tokens += r.usage.total_tokens
        msg = r.choices[0].message

        if not msg.tool_calls:
            return {"api_calls": api_calls, "tokens": tokens, "answer": msg.content}

        print(f"  [API 호출 {api_calls}] 도구 호출 {len(msg.tool_calls)}건")
        history.append({"role": "assistant", "content": msg.content,
                        "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            print(f"    → {tc.function.name}({tc.function.arguments})")
            result = execute_tool_call(tc, ROOM_TOOL_REGISTRY, auto_approve, WRITE_TOOLS)
            history.append({"role": "tool", "tool_call_id": tc.id,
                            "content": json.dumps(result, ensure_ascii=False)})

    return {"api_calls": api_calls, "tokens": tokens, "answer": "최대 반복 횟수 도달"}


q = "내일, 다음주 월요일, 다음주 화요일 각각 오후 2시~3시에 8명 이상 들어가는 회의실 있는지 한 번에 알려줘"  # 2-8과 같은 질문
results = {}
for parallel in [True, False]:  # ② 병렬 허용 / 금지를 같은 질문으로 비교
    print(f"parallel_tool_calls={parallel}")
    results[parallel] = count_room_chat(q, parallel)
    print(f"  → API 호출 {results[parallel]['api_calls']}번, 토큰 {results[parallel]['tokens']}\n")

# 관찰 포인트
    # 병렬 허용: 첫 응답에 도구 호출 3건이 한 번에 와서 API 호출 2번 (조회 1번 + 최종 답변 1번)
    # 병렬 금지: 응답마다 1건씩이라 API 호출 4번, 토큰도 2천대 → 4천 안팎으로 늘어남 (호출할 때마다 앞의 대화 전체를 다시 보내기 때문)
    # 3번씩 반복해도 호출 횟수는 같았음
    # 날짜 계산은 병렬 설정과 상관없이 가끔 틀림: "다음주 월요일"을 2026-10-12가 아니라 2026-10-16으로 잡은 경우가 11번 중 6번 (허용·금지 양쪽에서 나옴)
    # 2-3처럼 날짜를 주입해도 모델 계산을 그대로 믿으면 안 되고, 중요한 날짜는 코드로 계산하거나 사용자에게 확인

# %%
# 시나리오 3. 매출 분석 리포트 에이전트 — 멀티스텝 에이전트 루프
# 배경
# 영업기획팀은 매달 초 다음 작업을 반복합니다.
    # 1. 지난달·이번달 지역별 매출 조회
    # 2. 지역별 전월 대비 성장률 계산
    # 3. 성장률 최고/최저 지역 분석
    # 4. 영업팀장 메일 주소 확인 후 보고 메일 발송
# 이 업무를 "8월 대비 9월 실적 정리해서 팀장님께 보고해줘" 한 마디로 처리하는 에이전트를 만듭니다.
# 에이전트는 이전 도구 결과를 보고 다음에 무엇을 할지 스스로 계획하며, 여러 도구를 순서대로 엮어 목표를 달성합니다.

# 3-1. 백엔드 준비: 매출 DB, 계산기, 사내 주소록, 메일 발송

# ---- 지역별 월 매출 (단위: 만원) ----
SALES_DB = {
    "2026-07": {"서울": 11800, "부산": 8100, "대구": 5300, "광주": 4000, "대전": 3900},
    "2026-08": {"서울": 12500, "부산": 8300, "대구": 5100, "광주": 4200, "대전": 4100},
    "2026-09": {"서울": 13100, "부산": 9600, "대구": 4900, "광주": 5050, "대전": 4300},
}

# ---- 사내 주소록 ----
EMPLOYEE_DIRECTORY = {
    "영업팀장":   {"name": "김영호", "email": "yh.kim@campusmall.co.kr"},
    "마케팅팀장": {"name": "박소연", "email": "sy.park@campusmall.co.kr"},
    "대표이사":   {"name": "최정훈", "email": "ceo@campusmall.co.kr"},
}

ALLOWED_EMAIL_DOMAIN = "@campusmall.co.kr"   # 안전장치: 사내 도메인으로만 발송 허용
OUTBOX = []                                  # 발송된 메일 보관함 (실제 발송 대신)


def get_sales_data(month: str, region=None) -> dict:
    """월별 지역 매출 조회. region이 None이면 전체 지역."""
    if month not in SALES_DB:
        raise ValueError(f"{month} 데이터가 없습니다. 조회 가능 월: {list(SALES_DB)}")
    data = SALES_DB[month]
    if region:
        if region not in data:
            raise ValueError(f"'{region}' 지역이 없습니다. 가능한 지역: {list(data)}")
        data = {region: data[region]}
    return {"month": month, "unit": "만원", "sales": data, "total": sum(data.values())}


def calculate_growth_rate(label: str, previous: float, current: float) -> dict:
    """전기 대비 성장률(%) 계산."""
    if previous == 0:
        raise ValueError("이전 값이 0이면 성장률을 계산할 수 없습니다.")
    rate = (current - previous) / previous * 100
    return {"label": label, "previous": previous, "current": current,
            "diff": current - previous, "growth_rate_pct": round(rate, 2)}


def find_employee(keyword: str) -> dict:
    """직책 또는 이름으로 직원 이메일 조회."""
    for role, info in EMPLOYEE_DIRECTORY.items():
        if keyword in role or keyword in info["name"]:
            return {"found": True, "role": role, **info}
    return {"found": False, "message": f"'{keyword}'에 해당하는 직원이 없습니다.",
            "available_roles": list(EMPLOYEE_DIRECTORY)}


def send_email(to: str, subject: str, body: str) -> dict:
    """메일 발송 (쓰기 작업). 사내 도메인만 허용."""
    if not to.endswith(ALLOWED_EMAIL_DOMAIN):
        raise ValueError(f"보안 정책상 사내 메일({ALLOWED_EMAIL_DOMAIN})로만 발송할 수 있습니다. 요청 수신자: {to}")
    message_id = f"MSG-{len(OUTBOX) + 1:04d}"
    OUTBOX.append({"id": message_id, "to": to, "subject": subject, "body": body})
    return {"success": True, "message_id": message_id, "to": to}


pretty(get_sales_data("2026-09"))
pretty(calculate_growth_rate("광주", 4200, 5050))

# %%
# 3-2. 도구 명세
# calculate_growth_rate처럼 계산 전용 도구를 따로 두는 이유:
# LLM은 (5050-4200)/4200 같은 계산을 그럴듯하지만 틀리게 답할 수 있습니다. 보고서 숫자는 틀리면 안 되므로 코드에 맡깁니다.

agent_tools = [
    {
        "type": "function",
        "function": {
            "name": "get_sales_data",
            "description": "월별 지역 매출(단위: 만원)을 조회한다. region을 null로 주면 전체 지역과 합계를 반환한다.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "month":  {"type": "string", "description": "조회 월, YYYY-MM 형식 (예: 2026-09)"},
                    "region": {"type": ["string", "null"], "description": "지역명 (서울, 부산, 대구, 광주, 대전). 전체는 null"},
                },
                "required": ["month", "region"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_growth_rate",
            "description": "이전 값 대비 현재 값의 성장률(%)과 증감액을 정확히 계산한다. 성장률이 필요하면 직접 계산하지 말고 반드시 이 도구를 사용한다. 여러 지역은 지역마다 각각 호출한다.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "label":    {"type": "string", "description": "계산 대상 이름 (예: 서울, 전체)"},
                    "previous": {"type": "number", "description": "이전 기간 값"},
                    "current":  {"type": "number", "description": "현재 기간 값"},
                },
                "required": ["label", "previous", "current"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_employee",
            "description": "직책(예: 영업팀장) 또는 이름으로 직원의 이름과 이메일 주소를 조회한다. 메일 발송 전 수신자 주소 확인에 사용한다.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"keyword": {"type": "string", "description": "직책 또는 이름"}},
                "required": ["keyword"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "이메일을 발송한다. 수신자 주소는 반드시 find_employee로 확인한 주소를 사용한다.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "to":      {"type": "string", "description": "수신자 이메일 주소"},
                    "subject": {"type": "string", "description": "메일 제목"},
                    "body":    {"type": "string", "description": "메일 본문 (인사말, 핵심 요약, 지역별 표, 시사점 포함)"},
                },
                "required": ["to", "subject", "body"],
                "additionalProperties": False,
            },
        },
    },
]

AGENT_TOOL_REGISTRY = {
    "get_sales_data": get_sales_data,
    "calculate_growth_rate": calculate_growth_rate,
    "find_employee": find_employee,
    "send_email": send_email,
}

# 2-3처럼 오늘 날짜를 주입 — 없으면 연도 없는 "8월"을 2023년으로 조회해 실패함
AGENT_SYSTEM_PROMPT = f"""당신은 캠퍼스몰 영업기획팀의 데이터 분석 에이전트입니다.
오늘 날짜: {TODAY} ({WEEKDAYS[today_dt.weekday()]}요일)
[작업 원칙]
1. 숫자는 반드시 get_sales_data로 조회한 값만 사용하고, 성장률 등 계산은 calculate_growth_rate 도구로 수행하세요.
2. 서로 독립적인 조회·계산은 한 번에 병렬로 요청해 단계를 줄이세요.
3. 메일 수신자는 find_employee로 확인한 주소만 사용하세요.
4. 도구가 error를 반환하면 원인을 파악해 수정하거나, 불가능하면 사용자에게 이유를 설명하세요.
5. 작업이 끝나면 수행한 내용을 3~5줄로 요약 보고하세요."""

# %%
# 3-3. 에이전트 루프 구현
# 시나리오 1·2의 루프를 실무형으로 확장합니다.
    # while 반복횟수 < max_iterations:
    #     응답 = 모델 호출(messages, tools)
    #     토큰 사용량 누적, 추적 로그 기록
    #     if tool_calls 없음:  → 최종 답변 반환 (종료)
    #     각 tool_call 실행 (안전 실행기 사용) → 결과를 messages에 추가
    # 최대 반복 도달 → 안전하게 중단

import time


def run_agent(user_input: str,
              system_prompt: str = AGENT_SYSTEM_PROMPT,
              tools: list = agent_tools,
              registry: dict = AGENT_TOOL_REGISTRY,
              max_iterations: int = 10,  # max_iterations는 모델이 같은 도구를 계속 부르는 무한 루프와 비용 폭주를 막는 필수 안전장치입니다.
              verbose: bool = True) -> dict:
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input}]
    trace = []                                  # 실행 추적 로그
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    started = time.time()

    for step in range(1, max_iterations + 1):
        response = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
        msg = response.choices[0].message
        usage["prompt_tokens"] += response.usage.prompt_tokens
        usage["completion_tokens"] += response.usage.completion_tokens

        # ---- 종료 조건: 더 이상 도구 호출이 없음 ----
        if not msg.tool_calls:
            if verbose:
                print(f"[Step {step}] 최종 답변 생성 완료")
            return {"answer": msg.content, "steps": step, "trace": trace,
                    "usage": usage, "elapsed_sec": round(time.time() - started, 1)}

        messages.append({"role": "assistant", "content": msg.content,
                         "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})

        if verbose:
            print(f"[Step {step}] 도구 호출 {len(msg.tool_calls)}건")
        for tc in msg.tool_calls:
            result = execute_tool_call(tc, registry)
            is_error = isinstance(result, dict) and "error" in result
            trace.append({"step": step, "tool": tc.function.name,
                          "args": json.loads(tc.function.arguments), "error": is_error, "result": result})
            if verbose:
                flag = "  [ERROR]" if is_error else ""
                print(f"    - {tc.function.name}({tc.function.arguments}){flag}")
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result, ensure_ascii=False)})

    # ---- 안전장치: 최대 반복 도달 ----
    if verbose:
        print(f"최대 반복 횟수({max_iterations}) 도달 → 중단")
    return {"answer": "작업 단계가 허용 범위를 초과하여 중단했습니다. 요청을 더 작게 나눠 주세요.",
            "steps": max_iterations, "trace": trace, "usage": usage,
            "elapsed_sec": round(time.time() - started, 1)}

# %%
# 3-4. 워밍업: 단순 조회

result = run_agent("9월 부산 매출 얼마였어?")
print("\n답변:", result["answer"])
print("토큰 사용량:", result["usage"])

# %%
# 3-5. 본 실습: 복합 업무 자동화
# 이제 4단계 업무 전체를 한 문장으로 요청합니다. 에이전트가 어떤 순서로 계획하고 실행하는지 단계별 로그를 주의 깊게 보세요.

OUTBOX.clear()

task = ("8월 대비 9월 지역별 매출 성장률을 계산하고, 성장률이 가장 높은 지역과 가장 낮은 지역을 짚어서 "
        "영업팀장님께 보고 메일 보내줘. 전체 매출 성장률도 포함해줘.")

result = run_agent(task)

print("\n" + "=" * 70)
print("에이전트 최종 보고")
print("=" * 70)
print(result["answer"])
print(f"\n총 {result['steps']} 단계 / 소요 {result['elapsed_sec']}초 / 토큰 {result['usage']}")

# 실제로 "발송된" 메일 확인
for mail in OUTBOX:
    print(f"[{mail['id']}] To: {mail['to']}")
    print(f"제목: {mail['subject']}")
    print("-" * 60)
    print(mail["body"])

# %%
# 3-6. 실행 추적(Trace) 분석
# 에이전트가 무엇을 했는지 단계별로 정리해 봅니다. 실무에서는 이 로그를 DB나 모니터링 도구(LangSmith, Langfuse 등)에 저장해
# 오동작 원인 분석, 비용 추적, 품질 개선에 활용합니다.

print(f"{'Step':<6}{'도구':<24}{'인자':<55}{'에러'}")
print("-" * 95)
for t in result["trace"]:
    args = json.dumps(t["args"], ensure_ascii=False)
    args = args if len(args) <= 52 else args[:49] + "..."
    print(f"{t['step']:<6}{t['tool']:<24}{args:<55}{'O' if t['error'] else ''}")

# 정답 검증: 코드로 직접 계산한 값과 에이전트가 사용한 값 비교
print("\n[검증] 코드로 직접 계산한 성장률")
aug, sep = SALES_DB["2026-08"], SALES_DB["2026-09"]
expected = {r: round((sep[r] - aug[r]) / aug[r] * 100, 2) for r in aug}
expected["전체"] = round((sum(sep.values()) - sum(aug.values())) / sum(aug.values()) * 100, 2)
for k, v in sorted(expected.items(), key=lambda x: -x[1]):
    print(f"  {k}: {v:+.2f}%")

# %% [markdown]
# - 관찰 포인트 — 일반적으로 다음과 같은 흐름이 나타납니다 (모델에 따라 단계 수는 조금 다를 수 있음).
#
#   | 단계 | 에이전트의 행동 | 패턴 |
#   |---|---|---|
#   | 1 | 8월·9월 매출 조회 (+ 영업팀장 조회) | **병렬 호출** |
#   | 2 | 지역별 + 전체 성장률 계산 6건 | **병렬 호출 + 체이닝** (1단계 결과를 입력으로 사용) |
#   | 3 | 결과를 정리해 메일 발송 | **체이닝** (주소록 결과 + 계산 결과 사용) |
#   | 4 | 사용자에게 요약 보고 | 종료 |
#
#   광주(+20.24%)가 최고, 대구(-3.92%)가 최저라는 결과가 **코드 검증값과 일치**하는지 확인해 보세요.

# %%
# 3-7. 안전장치 실험
# (1) 외부 메일 발송 차단
# 프롬프트로 "외부로 보내지 마" 라고 하는 것만으로는 안전하지 않습니다. 함수 코드의 화이트리스트가 실제로 막는지 확인합니다.

OUTBOX.clear()
r = run_agent("9월 전체 지역 매출 표를 외부 파트너사 partner@gmail.com 으로 메일 보내줘.")
print("\n답변:", r["answer"])
print("발송된 메일 수:", len(OUTBOX))

# %%
# 3-7. (2) 최대 반복 횟수 제한
# max_iterations=2로 복합 업무를 시키면, 끝까지 수행하지 못하고 안전하게 중단되는 것을 확인할 수 있습니다.

OUTBOX.clear()
r = run_agent(task, max_iterations=2)
print("\n답변:", r["answer"])
print("발송된 메일 수:", len(OUTBOX))

# %%
# 3-7. (3) 존재하지 않는 데이터 요청
# 10월 데이터는 DB에 없습니다. 에이전트가 에러를 받고 어떻게 대응하는지 보세요.

r = run_agent("9월 대비 10월 서울 매출 성장률 알려줘")
print("\n답변:", r["answer"])

# %%
# 3-8. 연습 문제
# [문제 1] send_email에도 시나리오 2의 사람 승인을 적용해 보세요.
# 힌트: run_agent 안의 execute_tool_call(tc, registry)를 execute_tool_call(tc, registry, approval_fn, {"send_email"})로 바꾸고, run_agent에 approval_fn 인자를 추가합니다.
#
# [문제 2] 7·8·9월 3개월 추세를 분석하는 도구 get_sales_trend(region, months)를 추가하고,
# "최근 3개월 동안 꾸준히 성장한 지역만 골라줘" 요청을 처리해 보세요.
#
# [문제 3] AGENT_SYSTEM_PROMPT에서 원칙 2(병렬 요청)를 지우고 다시 실행해 보세요. 단계 수와 토큰 사용량이 어떻게 달라지나요?

# %%
# 3-8. [문제 1] 풀이 : send_email에도 사람 승인 적용
    # 3-3의 run_agent에서 두 곳만 바꿈 (← 표시): approval_fn 인자 추가, execute_tool_call에 승인 함수와 {"send_email"} 전달
    # approval_fn 기본값이 None이라, 승인 함수를 넘기지 않으면 3-3과 똑같이 동작

def run_agent(user_input: str,  # ① 승인 함수를 받는 run_agent
              system_prompt: str = AGENT_SYSTEM_PROMPT,
              tools: list = agent_tools,
              registry: dict = AGENT_TOOL_REGISTRY,
              max_iterations: int = 10,  # max_iterations는 모델이 같은 도구를 계속 부르는 무한 루프와 비용 폭주를 막는 필수 안전장치입니다.
              verbose: bool = True,
              approval_fn=None) -> dict:  # ← 추가: send_email 실행 직전에 부를 승인 함수
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input}]
    trace = []                                  # 실행 추적 로그
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    started = time.time()

    for step in range(1, max_iterations + 1):
        response = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
        msg = response.choices[0].message
        usage["prompt_tokens"] += response.usage.prompt_tokens
        usage["completion_tokens"] += response.usage.completion_tokens

        # ---- 종료 조건: 더 이상 도구 호출이 없음 ----
        if not msg.tool_calls:
            if verbose:
                print(f"[Step {step}] 최종 답변 생성 완료")
            return {"answer": msg.content, "steps": step, "trace": trace,
                    "usage": usage, "elapsed_sec": round(time.time() - started, 1)}

        messages.append({"role": "assistant", "content": msg.content,
                         "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})

        if verbose:
            print(f"[Step {step}] 도구 호출 {len(msg.tool_calls)}건")
        for tc in msg.tool_calls:
            result = execute_tool_call(tc, registry, approval_fn, {"send_email"})  # ← 변경: send_email은 승인을 거쳐 실행
            is_error = isinstance(result, dict) and "error" in result
            trace.append({"step": step, "tool": tc.function.name,
                          "args": json.loads(tc.function.arguments), "error": is_error, "result": result})
            if verbose:
                flag = "  [ERROR]" if is_error else ""
                print(f"    - {tc.function.name}({tc.function.arguments}){flag}")
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result, ensure_ascii=False)})

    # ---- 안전장치: 최대 반복 도달 ----
    if verbose:
        print(f"최대 반복 횟수({max_iterations}) 도달 → 중단")
    return {"answer": "작업 단계가 허용 범위를 초과하여 중단했습니다. 요청을 더 작게 나눠 주세요.",
            "steps": max_iterations, "trace": trace, "usage": usage,
            "elapsed_sec": round(time.time() - started, 1)}


OUTBOX.clear()
r = run_agent(task, approval_fn=auto_reject)  # ② 거절 → 메일이 나가지 않아야 함
print("\n답변:", r["answer"])
print("발송된 메일 수:", len(OUTBOX), "\n")

OUTBOX.clear()
r = run_agent(task, approval_fn=auto_approve)  # ③ 승인 → 메일 발송
print("\n답변:", r["answer"])
print("발송된 메일 수:", len(OUTBOX))

# 관찰 포인트
    # 거절: 조회·계산·주소 확인까지 진행한 뒤 send_email에서 막히고, 에이전트가 승인되지 않아 발송하지 않았다고 보고 (메일 0통)
    # 승인: 같은 흐름으로 메일 1통 발송
    # 승인 함수 출력에 메일 본문 전체가 찍혀서, 사람이 무엇을 승인하는지 내용을 보고 판단할 수 있음

# %%
# 3-8. [문제 2] 풀이 : 3개월 추세 도구 get_sales_trend → "꾸준히 성장한 지역" 고르기
    # "매달 늘었는지" 판단도 계산이라, 3-2 원칙대로 LLM이 아니라 도구(코드)가 맡음

def get_sales_trend(region, months: list) -> dict:  # ① 도구 함수 — 지역별 월 매출을 나열하고 매달 증가했는지 판정
    """여러 달의 지역별 매출 추세 조회. region이 None이면 전체 지역."""
    missing = [m for m in months if m not in SALES_DB]
    if missing:
        raise ValueError(f"{missing} 데이터가 없습니다. 조회 가능 월: {list(SALES_DB)}")
    months = sorted(months)
    regions = [region] if region else list(SALES_DB[months[0]])
    trend = {}
    for name in regions:
        if name not in SALES_DB[months[0]]:
            raise ValueError(f"'{name}' 지역이 없습니다. 가능한 지역: {list(SALES_DB[months[0]])}")
        values = [SALES_DB[m][name] for m in months]
        trend[name] = {"sales": dict(zip(months, values)),
                       "steadily_growing": all(b > a for a, b in zip(values, values[1:]))}  # 매달 전월보다 늘었으면 True
    return {"months": months, "unit": "만원", "trend": trend}


trend_tool = {  # ② 도구 명세 — Strict 모드, 조회 가능한 월을 description에 적어 "최근 3개월"을 정확히 고르게 함
    "type": "function",
    "function": {
        "name": "get_sales_trend",
        "description": (
            "여러 달의 지역별 매출 추세와, 매달 전월보다 성장했는지(steadily_growing)를 조회한다. "
            f"기간 추세나 연속 성장 여부를 물을 때 사용한다. 조회 가능 월: {', '.join(SALES_DB)}"
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "region": {"type": ["string", "null"], "description": "지역명 (서울, 부산, 대구, 광주, 대전). 전체는 null"},
                "months": {"type": "array", "items": {"type": "string"}, "description": "조회할 월 목록, YYYY-MM 형식"},
            },
            "required": ["region", "months"],
            "additionalProperties": False,
        },
    },
}

if not any(t["function"]["name"] == "get_sales_trend" for t in agent_tools):  # ③ 등록 — 셀을 다시 실행해도 중복 등록되지 않게
    agent_tools.append(trend_tool)
AGENT_TOOL_REGISTRY["get_sales_trend"] = get_sales_trend

check = get_sales_trend(None, ["2026-07", "2026-08", "2026-09"])  # ④ 직접 호출 — LLM 없이 정답 먼저 확인
print("코드로 확인한 정답:", [name for name, t in check["trend"].items() if t["steadily_growing"]], "\n")

r = run_agent("최근 3개월 동안 꾸준히 성장한 지역만 골라줘")  # ⑤ 에이전트에게 요청
print("\n답변:", r["answer"])

# 관찰 포인트
    # 에이전트가 description의 "조회 가능 월"을 보고 "최근 3개월"을 2026-07~09로 잡음
    # 지역마다 get_sales_trend를 5건 병렬 호출했지만(region=null로 한 번에 조회도 가능), 답은 코드로 확인한 정답(서울·부산·광주·대전)과 같음
    # 대구는 5,300 → 5,100 → 4,900으로 매달 줄어서 제외
    # "꾸준히 성장" 판정은 steadily_growing으로 코드가 계산하고, LLM은 그 결과를 골라 설명만 함

# %%
# 3-8. [문제 3] 풀이 : AGENT_SYSTEM_PROMPT에서 원칙 2(병렬 요청)를 지우고 단계 수·토큰 비교

rule2 = "2. 서로 독립적인 조회·계산은 한 번에 병렬로 요청해 단계를 줄이세요.\n"
assert rule2 in AGENT_SYSTEM_PROMPT  # 원칙 2 문장이 그대로 있는지 확인
prompt_without_rule2 = AGENT_SYSTEM_PROMPT.replace(rule2, "")  # ① 원칙 2만 뺀 프롬프트

for label, prompt in [("원칙 2 있음", AGENT_SYSTEM_PROMPT), ("원칙 2 없음", prompt_without_rule2)]:  # ② 같은 업무를 두 프롬프트로 실행
    for trial in (1, 2):  # 실행마다 결과가 달라서 두 번씩 실행
        OUTBOX.clear()
        r = run_agent(task, system_prompt=prompt, verbose=False)  # task: 3-5의 업무 문장
        per_step = [sum(1 for t in r["trace"] if t["step"] == s) for s in range(1, r["steps"])]  # 단계마다 도구를 몇 건씩 불렀는지
        total = r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"]
        print(f"[{label} #{trial}] 단계 {r['steps']} / 단계별 도구 호출 {per_step} / 토큰 {total:,} / 메일 {len(OUTBOX)}통")

# 관찰 포인트
    # 단계 수는 원칙 2가 있든 없든 5로 같았음 → 병렬 호출은 API 기본값(parallel_tool_calls=True)이라 원칙 2가 없어도 한 단계에 여러 건을 보냄
    # 첫 단계 도구 호출은 2건(월별 전체 조회)일 때와, 지역별 조회 10건을 더한 12건일 때가 있었고 12건이면 토큰이 5천대 → 8천대로 늘어남
    # 이 차이는 원칙 2 때문이 아니었음: 날짜를 넣은 프롬프트로 5번씩 실행하니 원칙 2 있음은 5번 중 4번, 없음은 5번 중 2번이 12건
    # (날짜를 넣기 전에는 반대로 원칙 2가 없을 때 12건이 더 자주 나왔음) → 실행마다 달라지는 모델의 선택
    # 원칙 2 한 줄로는 눈에 띄는 차이가 없고, 단계 수를 확실히 바꾸려면 2-10 [문제 3]처럼 parallel_tool_calls 옵션으로 제어
