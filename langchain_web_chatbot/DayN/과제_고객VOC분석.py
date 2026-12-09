# %%
# Phase 0. 환경 설정

# 1. 패키지 설치
# %pip install -q langchain langchain-openai python-dotenv pydantic

# 2. 실행 환경 감지
try:
    import google.colab
    IS_COLAB = True
    print("Google Colab")
except ImportError:
    IS_COLAB = False
    print("로컬 Jupyter")

# 3. API 키 로드
import os

if IS_COLAB:
    from google.colab import userdata
    os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
else:
    from dotenv import load_dotenv
    load_dotenv()

print("API 키 OK" if os.environ.get("OPENAI_API_KEY") else "키 없음")


import re
from collections import Counter
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)  # temperature=0: 같은 입력에 최대한 같은 답

# %%
# Phase 1. PydanticOutputParser — 고객 문의를 객체로 (문제 1)
# 시나리오: 신선식품 이커머스 FreshMart(가상)의 CS 자동화 — 문의 분류 + 답변 초안 + 담당팀·우선순위·SLA 자동 배정
# 5단계 패턴: 스키마 → 파서 → 프롬프트 → LLM → 체인

INQUIRY = """주문번호 FM-20261005-1182 입니다. 어제 받은 딸기 한 박스가 절반 이상 물러서 먹을 수가 없네요.
사진 첨부했습니다. 환불이나 재배송 해주세요. 이번이 두 번째라 정말 실망입니다."""  # 분석할 고객 문의 (재료)

# ① 스키마 — 결과 양식: 유형 / 감정 / 긴급도 / 주문번호 / 요약 (TODO 1-1)
class InquiryAnalysis(BaseModel):
    category: Literal["배송", "환불/교환", "상품품질", "결제", "회원/계정", "기타"] = Field(description="문의 유형")  # Literal: 6개 중 하나만 허용
    sentiment: Literal["positive", "negative", "neutral"]  # Literal: 3개 중 하나만 허용 → 뒤에서 if 분기가 안전
    urgency: int = Field(ge=1, le=5, description="긴급도 1(낮음)~5(매우 높음)")  # ge=1, le=5: 범위 밖이면 파서가 에러로 막음
    order_id: Optional[str] = Field(default=None, description="주문번호(FM-로 시작). 없으면 null")  # Optional: 문자열 또는 None
    summary: str = Field(description="20자 이내 한 줄 요약")  # description: LLM에게 주는 안내일 뿐 강제 아님

# ② 파서 — 위 양식으로 해석하는 해석기 (TODO 1-2)
parser_inquiry = PydanticOutputParser(pydantic_object=InquiryAnalysis)

# ③ 프롬프트 — LLM에게 보낼 메시지 틀 (TODO 1-3)
prompt_inquiry = ChatPromptTemplate.from_messages([
    ("system", "당신은 FreshMart(신선식품 이커머스) CS 분석가입니다. 고객 문의를 분석하세요. 한국어로.\n\n{format_instructions}"),
    ("human", "{inquiry}"),
]).partial(format_instructions=parser_inquiry.get_format_instructions())  # partial: 양식 안내문을 미리 채워 넣음

chain_analysis = prompt_inquiry | llm | parser_inquiry  # ④ LLM(Phase 0의 llm 재사용), ⑤ 체인 — | 로 이어 붙이기 (TODO 1-4)

r = chain_analysis.invoke({"inquiry": INQUIRY})
print(r)

# 체크 1
assert isinstance(r, InquiryAnalysis), "결과가 InquiryAnalysis 객체가 아닙니다"
assert 1 <= r.urgency <= 5, "urgency 범위 오류"
assert r.order_id == "FM-20261005-1182", f"주문번호 추출 확인: {r.order_id}"
assert InquiryAnalysis.model_fields["urgency"].metadata, "urgency에 ge/le 검증이 없습니다"
print("문제 1 통과")

# %%
# Phase 2. RunnableParallel — 분석 + 답변 초안 동시 실행 (문제 2)

# 답변 초안 체인 — 고객이 읽을 문장이 목적 (TODO 2-1)
chain_reply = (
    ChatPromptTemplate.from_messages([
        ("system", "당신은 FreshMart(신선식품 이커머스) CS 상담원입니다. 고객 문의에 보낼 답변 초안을 작성하세요.\n"
                   "반드시 지킬 조건:\n"
                   "1. 존댓말, 마침표 기준 전체 3~4문장 (5문장 이상 금지)\n"
                   "2. 순서: 사과 1문장 → 조치 안내 1~2문장 → 마무리 인사 1문장\n"
                   "   '안녕하세요'나 '감사합니다'만 있는 짧은 문장을 따로 쓰지 말고 다른 문장에 합치세요.\n"  # LLM이 인사말을 별도 문장으로 세서 5문장이 되는 것 방지
                   "   예) 고객님, 불편을 드려 진심으로 사과드립니다. / 말씀하신 상품 상태를 확인한 후 처리 방법을 안내드리겠습니다. / 이용에 불편을 드려 다시 한번 죄송하며, 문의해 주셔서 감사합니다.\n"  # 3문장 예시로 구조를 보여줌
                   "3. 환불·재배송·보상·해결 시점을 약속하지 마세요. "
                   "'해결해드리겠습니다', '빠른 시일 내에' 같은 표현 대신 '확인 후 안내드리겠습니다'처럼 쓰세요."),  # 결과·시점 약속 금지 (확정되지 않은 보상 약속 방지)
        ("human", "{inquiry}"),  # 분석 체인과 같은 입력 키 → RunnableParallel로 묶을 수 있음 (다르면 KeyError)
    ]) | llm | StrOutputParser()  # 사람이 읽을 문장 → 객체 대신 문자열
)

# 분석 + 답변 동시 실행 (TODO 2-2)
cs_v1 = RunnableParallel(analysis=chain_analysis, reply=chain_reply)  # 같은 입력을 두 체인에 동시에 → 결과는 dict

r = cs_v1.invoke({"inquiry": INQUIRY})
print(r["analysis"])
print("-" * 40)
print(r["reply"])

# 체크 2
assert set(r.keys()) == {"analysis", "reply"}, f"키 확인: {r.keys()}"
assert isinstance(r["analysis"], InquiryAnalysis)
assert isinstance(r["reply"], str) and len(r["reply"]) > 20
print("문제 2 통과")

# %%
# Phase 3. RunnableLambda — 규칙 기반 티켓 라우팅 (문제 3)
# LLM은 판단(분류)만, 업무 규칙은 코드로 → 규칙이 바뀌어도 프롬프트를 건드리지 않음

TEAM_MAP = {  # category → 담당팀 (없으면 "CS팀")
    "배송": "물류팀",
    "환불/교환": "CS팀",
    "상품품질": "품질관리팀",
    "결제": "결제팀",
    "회원/계정": "CS팀",
    "기타": "CS팀",
}

# 티켓 스키마 — 라우팅 결과 양식 (TODO 3-1)
class Ticket(BaseModel):  # 함수 반환도 Pydantic 객체 → 다음 단계에서 t.priority로 접근 (dict면 AttributeError)
    priority: Literal["P1", "P2", "P3"]  # Literal: 3단계 우선순위만 허용
    team: str
    sla_hours: int = Field(description="응답 기한(시간)")
    title: str

# 라우팅 함수 — 위에서부터 먼저 걸리는 규칙 적용 (TODO 3-2)
def make_ticket(x) -> Ticket:
    a = x["analysis"]  # x = cs_v1의 병렬 결과 dict
    team = TEAM_MAP.get(a.category, "CS팀")  # 매핑에 없으면 CS팀
    if a.urgency >= 4 and a.sentiment == "negative":  # 긴급도 4 이상 + 부정 → P1, SLA 2시간
        return Ticket(priority="P1", team=team, sla_hours=2, title=f"[긴급] {a.summary}")
    if a.urgency >= 2:  # 긴급도 2 이상 → P2, SLA 24시간
        return Ticket(priority="P2", team=team, sla_hours=24, title=a.summary)
    return Ticket(priority="P3", team=team, sla_hours=72, title=a.summary)  # 그 외 → P3, SLA 72시간

# cs_v1 뒤에 라우팅 연결 (TODO 3-3)
cs_v2 = cs_v1 | RunnableLambda(make_ticket)  # RunnableLambda: 일반 함수를 체인 단계로

print(cs_v2.invoke({"inquiry": INQUIRY}))

# 체크 3 — LLM 없이 규칙만 단위 테스트
def _fake(category, sentiment, urgency):
    return {"analysis": InquiryAnalysis(category=category, sentiment=sentiment,
                                        urgency=urgency, order_id=None, summary="테스트"),
            "reply": ""}

t = make_ticket(_fake("상품품질", "negative", 5))
assert (t.priority, t.team, t.sla_hours) == ("P1", "품질관리팀", 2), t
assert t.title.startswith("[긴급]")
assert make_ticket(_fake("배송", "neutral", 4)).priority == "P2"  # negative가 아니면 P1 아님
assert make_ticket(_fake("결제", "negative", 3)).team == "결제팀"
t = make_ticket(_fake("기타", "positive", 1))
assert (t.priority, t.sla_hours) == ("P3", 72), t
print("문제 3 통과")

# %%
# Phase 4. RunnablePassthrough — 원문 보존 (문제 4)
# 상담원은 요약만이 아니라 고객 원문도 봐야 함

cs_v3 = RunnableParallel(
    analysis=chain_analysis,
    reply=chain_reply,
    original=RunnablePassthrough(),  # 입력을 손대지 않고 그대로 통과 (TODO 4-1)
)

r = cs_v3.invoke({"inquiry": INQUIRY})
print(r["original"])

# 체크 4
assert r["original"] == {"inquiry": INQUIRY}
print("문제 4 통과")

# %%
# Project P-1. 개인정보(PII) 마스킹 — LLM에 보내기 전에
# 전체 흐름: 고객 문의 → P-1 마스킹 → P-2 분석 + 답변 + 태깅 + 원문 (동시) → P-3 최종 티켓 → P-4 batch + 리포트 → P-5 Slack 메시지
# 외부 LLM API로 전화번호·이메일을 그대로 보내면 안 됨 → 정규식으로 먼저 가림

PHONE_RE = re.compile(r"(?<!\d)(01[016789])-?(\d{3,4})-?(\d{4})(?!\d)")  # 그룹1: 앞자리, 그룹2: 가운데, 그룹3: 끝 4자리
EMAIL_RE = re.compile(r"([A-Za-z0-9._%+-]{2})[A-Za-z0-9._%+-]*@")  # 그룹1: 아이디 앞 2글자

# 마스킹 함수 — 입력 dict → 출력 dict, 키 이름 유지 (TODO P-1)
def mask_pii(x: dict) -> dict:
    text = x["inquiry"]
    text = PHONE_RE.sub(r"\1-****-\3", text)  # 010-2345-6789 / 01023456789 → 010-****-6789
    text = EMAIL_RE.sub(r"\1***@", text)  # kimfresh@naver.com → ki***@naver.com
    return {**x, "inquiry": text}  # 키 이름을 유지해야 뒤 체인들의 {inquiry}가 그대로 동작

print(mask_pii({"inquiry": "연락처 01023456789, 메일 kimfresh@naver.com"}))

# 체크 P-1
t = mask_pii({"inquiry": "연락처 010-2345-6789, 01098765432, 메일 kimfresh@naver.com, 주문 FM-20261005-1182"})["inquiry"]
assert "010-****-6789" in t, t
assert "010-****-5432" in t, t
assert "ki***@naver.com" in t, t
assert "FM-20261005-1182" in t, "주문번호는 마스킹되면 안 됩니다"  # 앞이 숫자인 01은 (?<!\d)로 제외됨
print("P-1 통과:", t)

# %%
# Project P-2. 이슈 태깅 체인 — 다중 선택 list[Literal]

# ① 스키마 — 결과 양식: 이슈(복수) / 보상 검토 여부 (TODO P-2-1)
class VOCTags(BaseModel):
    issues: list[Literal["신선도", "포장", "배송지연", "오배송", "결제오류", "앱오류", "칭찬", "기타"]] = Field(description="문의에 포함된 이슈 (복수 선택)")  # list[Literal]: 여러 개 선택 가능, 단 정해진 값만
    needs_compensation: bool = Field(description="보상(환불·재배송·쿠폰) 검토 필요 여부")

    @field_validator("issues")  # 파서가 객체를 만들 때 자동 실행되는 검증·정리 함수
    @classmethod
    def drop_etc(cls, v):
        others = [i for i in v if i != "기타"]
        return others or ["기타"]  # 다른 이슈가 있으면 '기타' 제거 — 프롬프트로 안 지켜져서 코드로 강제

# ② 파서 — 위 양식으로 해석하는 해석기 (TODO P-2-2)
parser_tags = PydanticOutputParser(pydantic_object=VOCTags)

chain_tags = (
    # ③ 프롬프트 — LLM에게 보낼 메시지 틀
    ChatPromptTemplate.from_messages([
        ("system", "FreshMart 고객 문의에 이슈 태그를 붙이고 보상 검토 필요 여부를 판단하세요.\n"
                   "'기타'는 다른 이슈에 하나도 해당하지 않을 때만 단독으로 쓰세요.\n\n{format_instructions}"),  # 다른 태그와 '기타'가 함께 붙는 것 방지
        ("human", "{inquiry}"),
    ]).partial(format_instructions=parser_tags.get_format_instructions())
    | llm | parser_tags  # ④ LLM, ⑤ 체인 — | 로 이어 붙이기
)

print(chain_tags.invoke({"inquiry": INQUIRY}))

# 체크 P-2
tags = chain_tags.invoke({"inquiry": INQUIRY})
assert isinstance(tags, VOCTags)
assert "신선도" in tags.issues, tags
assert tags.needs_compensation is True, tags
print("P-2 통과")

# %%
# Project P-3. 전체 파이프라인 조립 + 최종 티켓
# 추가 규칙: 보상 검토가 필요한데 우선순위가 P3이면 → P2, SLA 24시간으로 상향

# ① 결과 양식 — 티켓 + 태그 + 답변 초안 + 마스킹된 원문 (TODO P-3-1)
class FinalTicket(BaseModel):
    ticket: Ticket  # 스키마 안에 스키마를 넣을 수 있음 (중첩)
    issues: list[str]
    needs_compensation: bool
    reply_draft: str
    masked_text: str

# ② 최종 티켓 생성 함수 — make_ticket 재사용 + 보상 규칙 추가 (TODO P-3-2)
def build_final(x) -> FinalTicket:
    ticket = make_ticket(x)  # 기존 우선순위 규칙 재사용
    if x["tags"].needs_compensation and ticket.priority == "P3":  # 보상 필요 + P3 → P2 상향
        ticket = ticket.model_copy(update={"priority": "P2", "sla_hours": 24})  # model_copy: 일부 필드만 바꾼 새 객체
    return FinalTicket(
        ticket=ticket,
        issues=x["tags"].issues,
        needs_compensation=x["tags"].needs_compensation,
        reply_draft=x["reply"],
        masked_text=x["original"]["inquiry"],  # original은 마스킹 후 입력이 통과된 것
    )

# ③ 파이프라인 조립 — 마스킹 → 4개 동시 실행 → 최종 티켓 (TODO P-3-3)
cs_pipeline = (
    RunnableLambda(mask_pii)  # 마스킹을 맨 앞에 → LLM에는 가려진 문장만 전달
    | RunnableParallel(
        analysis=chain_analysis,  # → InquiryAnalysis
        reply=chain_reply,  # → 문자열
        tags=chain_tags,  # → VOCTags
        original=RunnablePassthrough(),  # → 마스킹된 입력 dict 그대로
    )
    | RunnableLambda(build_final)  # 병렬 결과 dict가 build_final의 x로 들어감
)

final = cs_pipeline.invoke({"inquiry": INQUIRY})
print(final.model_dump_json(indent=2))

# 체크 P-3
assert isinstance(final, FinalTicket)
assert final.ticket.priority in ("P1", "P2")

# 규칙 단위 테스트: 보상 필요 + P3 → P2 상향
x = _fake("기타", "neutral", 1)
x["tags"] = VOCTags(issues=["앱오류"], needs_compensation=True)
x["original"] = {"inquiry": "테스트"}
f = build_final(x)
assert (f.ticket.priority, f.ticket.sla_hours) == ("P2", 24), f.ticket
print("P-3 통과")

# %%
# Project P-4. 하루치 문의 batch + 일일 리포트

INQUIRIES = [
    {"inquiry": INQUIRY},
    {"inquiry": "배송 예정일이 10/5였는데 아직도 안 왔어요. 아이 이유식 재료라 급합니다. 010-2345-6789로 바로 연락 주세요."},
    {"inquiry": "결제는 됐는데 주문 내역에 안 보여요. 카드값이 두 번 빠진 것 같습니다. kimfresh@naver.com 으로 내역 보내주세요."},
    {"inquiry": "지난번 배송 기사님이 비 오는 날에도 너무 친절하셨어요. 감사 인사 꼭 전해주세요!"},
    {"inquiry": "앱에서 쿠폰 적용 버튼이 안 눌려요. 급한 건 아니고 다음 주문 때 쓰려고요."},
]

# batch 실행 (TODO P-4-1)
results = cs_pipeline.batch(INQUIRIES, config={"max_concurrency": 3})  # max_concurrency=3: 동시 호출 수 제한 (API rate limit 대응)

# 일일 리포트 (TODO P-4-2)
for f in sorted(results, key=lambda f: f.ticket.priority):  # P1 → P2 → P3 순서로 정렬
    print(f"[{f.ticket.priority}] {f.ticket.team:<6} | {f.ticket.title}")

print("\n우선순위별:", Counter(f.ticket.priority for f in results))  # Counter: 값별 개수 세기
print("팀별:", Counter(f.ticket.team for f in results))
print("P1 목록:", [f.ticket.title for f in results if f.ticket.priority == "P1"])

# 체크 P-4
assert len(results) == 5 and all(isinstance(f, FinalTicket) for f in results)
assert all("010-2345-6789" not in f.masked_text for f in results), "전화번호가 마스킹되지 않았습니다"
assert all("kimfresh@" not in f.masked_text for f in results), "이메일이 마스킹되지 않았습니다"
assert results[3].ticket.priority != "P1", "칭찬 문의가 P1으로 분류되면 안 됩니다"
assert any(f.ticket.priority == "P1" for f in results), "P1이 최소 1건은 있어야 합니다"
print("P-4 통과")

# %%
# Project P-5. Slack 알림 메시지 포맷
# 출력 형식:
#   [P1] [긴급] 딸기 품질 불량, 재발 고객
#   담당: 품질관리팀 | SLA 2h | 보상검토
#   이슈: 신선도, 포장

# FinalTicket → Slack에 올릴 문자열 (TODO P-5)
def to_slack(f: FinalTicket) -> str:
    t = f.ticket
    head = f"[{t.priority}] {t.title}"  # 1줄: 우선순위 + 제목
    meta = f"담당: {t.team} | SLA {t.sla_hours}h" + (" | 보상검토" if f.needs_compensation else "")  # 2줄: 보상 검토 대상만 표시
    issues = "이슈: " + ", ".join(f.issues)  # 3줄: 이슈 목록
    return "\n".join([head, meta, issues])

for f in results:
    print(to_slack(f))
    print()
