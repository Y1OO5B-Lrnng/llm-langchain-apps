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


from typing import Literal, Optional
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# %%
# Phase 1. PydanticOutputParser — 자연어를 객체로
# 5단계 패턴: 스키마 → 파서 → 프롬프트 → LLM → 체인

class Summary(BaseModel):  # ① 스키마 — 결과 양식(제목 / 감정 / 핵심)
    title: str = Field(description="짧은 제목")
    sentiment: Literal["positive", "negative", "neutral"]
    key_points: list[str] = Field(description="핵심 2-3개")

parser = PydanticOutputParser(pydantic_object=Summary)  # ② 파서 — 양식 안내문 생성 + LLM 답을 Summary 객체로 변환

prompt = ChatPromptTemplate.from_messages([  # ③ 프롬프트 — LLM에게 보낼 메시지 틀
    ("system", "텍스트를 분석합니다. 한국어로.\n\n{format_instructions}"),
    ("human", "{text}"),
]).partial(format_instructions=parser.get_format_instructions())

chain_summary = prompt | llm | parser  # ④ LLM(Phase 0에서 만든 llm 재사용), ⑤ 체인 — | 로 이어 붙이기

r = chain_summary.invoke({"text": "신제품 출시를 6월에서 7월로 연기하기로 했습니다."})
print(r)

# %%
# Phase 2. RunnableParallel — 여러 체인 결합

# 자연어 답장 체인 추가 (StrOutputParser)
chain_notice = (
    ChatPromptTemplate.from_messages([
        ("system", "팀원에게 알릴 한 줄 안내문을 작성하세요."),
        ("human", "{text}"),
    ]) | llm | StrOutputParser()
)

combined = RunnableParallel(summary=chain_summary, notice=chain_notice)

r = combined.invoke({"text": "신제품 출시를 6월에서 7월로 연기하기로 했습니다."})
print(r["summary"])
print(r["notice"])

# %%
# Phase 3. RunnableLambda — 함수도 체인에 (결과는 Pydantic으로)

class Decision(BaseModel):
    urgent: bool
    note: str

def route(x) -> Decision:
    s = x["summary"]
    return Decision(urgent=(s.sentiment == "negative"), note=s.title)

chain_routed = combined | RunnableLambda(route)

d = chain_routed.invoke({"text": "신제품 출시 연기"})
print(d)

# %%
# Phase 4. RunnablePassthrough — 원본 보존

full = RunnableParallel(
    summary=chain_summary,
    notice=chain_notice,
    original=RunnablePassthrough(),
)
r = full.invoke({"text": "신제품 출시 연기"})
print(r["original"])  # 입력 그대로 통과

# %% [markdown]
# ---

# %%
# (재료) 분석할 기사 — 5단계에는 들어가지 않는 입력 데이터
SAMPLE = """[테크크런치] NovaTech, B2B 챗봇 시장 점유율 1위 등극.
LLM 챗봇을 금융·제조 대기업 50여 곳에 공급하며 전년 대비 200% 성장.
다만 일부 고객사는 응답 속도 개선이 필요하다고 지적."""

# 모니터링 대상: NovaTech (가상 AI 스타트업, B2B 챗봇 솔루션)
# 전체 흐름: 기사 → 분석 + 임원 요약 + 태깅 (동시) → 대응 라우팅 (즉시 알림 / 일일 브리핑 / 보관)
# 확인 포인트: sentiment, impact_score가 기사 내용과 맞는가

# %%
# Project Step 1. 기사 분석 — NewsAnalysis (PydanticOutputParser)
# 분석 체인 — 자사 관점에서

# ① 스키마 — 결과 양식: 헤드라인 / 감정 / 영향도 / 리스크 여부
class NewsAnalysis(BaseModel):
    headline: str = Field(description="15자 이내 헤드라인")  # description: LLM에게 주는 안내일 뿐 강제 아님 (15자 넘을 수 있음)
    sentiment: Literal["positive", "negative", "mixed", "neutral"]  # Literal: 4개 값 중 하나만 허용 → 뒤에서 if 분기가 안전
    impact_score: int = Field(ge=0, le=10, description="자사 영향도 0-10")  # ge=0, le=10: 0~10 밖의 점수는 파서가 에러로 막음
    contains_risk: bool = Field(description="평판/사업 리스크 언급 여부")

# ② 파서 — 위 양식으로 해석하는 해석기
p1 = PydanticOutputParser(pydantic_object=NewsAnalysis)  # 이름이 parser가 아니라 p1

chain_analysis = (
    # ③ 프롬프트 — LLM에게 보낼 메시지 틀
    ChatPromptTemplate.from_messages([
        ("system", "자사(NovaTech, B2B AI 챗봇 스타트업) 관점에서 기사를 분석합니다.\n\n{format_instructions}"),
        ("human", "{article}"),
    ]).partial(format_instructions=p1.get_format_instructions())
    | llm | p1  # ④ LLM, ⑤ 체인 — | 로 이어 붙이기
)
print(chain_analysis.invoke({"article": SAMPLE}))

# %%
# Project Step 2. 임원 보고용 3문장 요약 — StrOutputParser

chain_brief = (
    ChatPromptTemplate.from_messages([
        ("system", "임원 보고용 *정확히 3문장* 요약: 사실 / 자사 관련성 / 시사점."),
        ("human", "{article}"),  # Step 1과 같은 입력 키 → Step 3에서 RunnableParallel로 묶을 수 있음 (다르면 KeyError)
    ]) | llm | StrOutputParser()  # 사람이 읽을 문장이 목적 → 객체 대신 문자열 (후속 코드가 값을 꺼내 쓰면 Pydantic)
)
print(chain_brief.invoke({"article": SAMPLE}))
# 확인 포인트: 정확히 3문장(사실 / 자사 관련성 / 시사점)으로 끝나는가

# %%
# Project Step 3. 태깅 + RunnableParallel로 3개 체인 묶기

class NewsTags(BaseModel):
    topics: list[Literal["제품", "재무", "인사", "기술", "규제", "경쟁사", "기타"]]  # list[Literal]: 여러 개 선택 가능, 단 정해진 값만
    teams: list[Literal["PR", "마케팅", "프로덕트", "법무", "재무"]] = Field(
        description="이 기사를 봐야 할 사내 팀"
    )

p2 = PydanticOutputParser(pydantic_object=NewsTags)
chain_tags = (
    ChatPromptTemplate.from_messages([
        ("system", "기사에 적절한 주제와 관련 팀 태그.\n\n{format_instructions}"),
        ("human", "{article}"),
    ]).partial(format_instructions=p2.get_format_instructions())
    | llm | p2
)

# 3개 체인 동시 실행
monitor_v1 = RunnableParallel(  # 같은 입력({article})을 3개 체인에 동시에 → 이유: ① 속도(병렬) ② 체인 추가·제거가 한 줄
    analysis=chain_analysis,  # → r["analysis"]: NewsAnalysis 객체
    brief=chain_brief,  # → r["brief"]: 문자열
    tags=chain_tags,  # → r["tags"]: NewsTags 객체
)

r = monitor_v1.invoke({"article": SAMPLE})  # 결과는 dict
print(f"{r['analysis'].headline} | 영향도 {r['analysis'].impact_score}")
print(f"태그: {r['tags'].topics} / 팀: {r['tags'].teams}")
# 확인 포인트: topics, teams가 여러 개 선택되는가

# %%
# Project Step 4. 대응 라우팅 — RunnableLambda
# 판단 규칙(비즈니스 룰)은 LLM이 아니라 일반 함수로 → 매번 같은 기준으로 분기

class PRAction(BaseModel):  # 함수 반환도 Pydantic 객체 → 다음 단계에서 a.priority로 접근 (dict면 AttributeError)
    priority: Literal["alert_now", "daily_brief", "archive"]
    channel: Literal["slack_urgent", "slack_daily", "notion"]
    message: str

def route_pr(x) -> PRAction:
    a = x["analysis"]  # x = Step 3의 병렬 결과 dict
    if a.sentiment == "negative" and a.impact_score >= 7:  # 부정 + 영향도 7 이상 → 즉시 알림
        return PRAction(priority="alert_now", channel="slack_urgent",
                       message=f"즉시 대응: {a.headline}")
    if a.impact_score >= 4:  # 영향도 4 이상 → 일일 브리핑
        return PRAction(priority="daily_brief", channel="slack_daily",
                       message=f"브리핑: {a.headline}")
    return PRAction(priority="archive", channel="notion",  # 나머지 → 보관
                   message=f"보관: {a.headline}")

monitor_v2 = monitor_v1 | RunnableLambda(route_pr)  # 병렬 결과 dict가 route_pr의 x로 들어감
print(monitor_v2.invoke({"article": SAMPLE}))
# 확인 포인트: 분기 결과가 sentiment + impact_score와 일치하는가

# %%
# Project Step 5. 여러 기사 batch 처리

ARTICLES = [
    {"article": SAMPLE},
    {"article": "NovaTech 일부 고객사 데이터 유출 의혹. 회사는 부인. 보안 업계 우려 제기."},
    {"article": "정부, AI 산업 5조원 지원금 편성. 스타트업·연구기관 대상."},
]
for a in monitor_v2.batch(ARTICLES):  # batch: 입력 리스트 → 결과 리스트 (내부 병렬), 체인 코드는 그대로
    print(a.message)
# 확인 포인트: 부정 기사(데이터 유출 의혹)만 즉시 대응 채널로 가는가

# %%
# 도전과제 A. 경쟁사 비교 체인 — CompetitorComparison

# ① 스키마 — 결과 양식: 경쟁사 / 자사 위치 / 강점 / 약점 / 대응 제안
class CompetitorComparison(BaseModel):
    competitors: list[str] = Field(description="기사에 직접 언급된 경쟁사 이름. 없으면 빈 리스트")
    our_position: Literal["우위", "대등", "열위", "언급없음"] = Field(  # Literal: 이 4개 외의 값은 에러
        description="경쟁사 대비 자사 위치. 경쟁사 언급이 없으면 반드시 '언급없음'"
    )
    our_strengths: list[str] = Field(description="기사에서 드러난 자사 강점 0-3개")
    our_weaknesses: list[str] = Field(description="기사에서 드러난 자사 약점 0-3개")
    counter_action: str = Field(description="경쟁 대응을 위한 한 줄 제안")

# ② 파서 — 위 양식으로 해석하는 해석기
p3 = PydanticOutputParser(pydantic_object=CompetitorComparison)  # 파서를 만든 순서대로 p1, p2, p3

chain_compare = (
    # ③ 프롬프트 — LLM에게 보낼 메시지 틀
    ChatPromptTemplate.from_messages([
        ("system", "자사(NovaTech, B2B AI 챗봇 스타트업) 관점에서 기사 속 경쟁 구도를 비교합니다.\n"
                   "기사에 없는 경쟁사를 지어내지 마세요. 강점/약점도 기사 내용에 근거해서만 작성하세요.\n\n"  # 환각 방지
                   "{format_instructions}"),
        ("human", "{article}"),
    ]).partial(format_instructions=p3.get_format_instructions())
    | llm | p3  # ④ LLM, ⑤ 체인 — | 로 이어 붙이기
)

SAMPLE_COMP = """[전자신문] ChatFlow, 응답 속도 2배 개선한 신규 엔진 공개.
업계 1위 NovaTech를 추격하며 금융권 고객 10곳을 새로 확보.
NovaTech는 여전히 고객 수에서 앞서지만 속도 경쟁에서는 밀린다는 평가."""  # ChatFlow: 가상 경쟁사 (B2B 챗봇 2위)

c = chain_compare.invoke({"article": SAMPLE_COMP})
print(f"경쟁사: {c.competitors} | 자사 위치: {c.our_position}")
print(f"강점: {c.our_strengths}")
print(f"약점: {c.our_weaknesses}")
print(f"대응: {c.counter_action}")

# %%
# 도전과제 B. 4개 체인 병렬 + 경쟁 구도를 반영한 라우팅
# 흐름: 기사 → 분석 + 요약 + 태깅 + 경쟁사 비교 (동시) → 대응 라우팅

# ① 병렬 묶기 — 기존 3개 체인 + 경쟁사 비교 체인을 동시에 실행
monitor_v3 = RunnableParallel(
    analysis=chain_analysis,
    brief=chain_brief,
    tags=chain_tags,
    compare=chain_compare,  # 이 한 줄 추가로 확장 — 기존 체인은 수정 없음
)

# ② 결과 양식 — 기존 PRAction에 경쟁 정보를 더한 라우팅 결과
class CompetitorPRAction(PRAction):  # 상속: PRAction 필드 + 경쟁 정보
    competitors: list[str]
    our_position: str
    counter_action: Optional[str] = None

# ③ 라우팅 함수 — 기존 규칙 + 경쟁 구도 규칙
def route_pr_v3(x) -> CompetitorPRAction:
    base = route_pr(x)  # 기존 룰(sentiment + impact) 재사용
    c = x["compare"]
    position = c.our_position if c.competitors else "언급없음"  # 경쟁사가 없으면 코드로 강제 (LLM이 '시장 1위'만 보고 우위라 답할 때가 있음)
    action = base.model_dump()
    if position == "열위" and base.priority == "archive":  # 경쟁 열위 기사는 영향도가 낮아도 보관 대신 브리핑으로
        action.update(priority="daily_brief", channel="slack_daily",
                      message=f"경쟁 열위: {x['analysis'].headline}")
    return CompetitorPRAction(
        **action,
        competitors=c.competitors,
        our_position=position,
        counter_action=c.counter_action if position != "언급없음" else None,
    )

# ④ 체인 연결 — 병렬 결과 dict → 라우팅 함수
monitor_v4 = monitor_v3 | RunnableLambda(route_pr_v3)  # RunnableLambda: 일반 함수를 체인 단계로

# ⑤ batch 실행 — 경쟁사 기사 3건 + 경쟁사 없는 기사 1건
ARTICLES_COMP = [
    {"article": SAMPLE_COMP},
    {"article": "BotWorks, 빅테크 자본으로 B2B 챗봇 시장 진출. 무료 요금제로 NovaTech·ChatFlow 고객 공략 예고."},  # BotWorks: 가상 경쟁사 (빅테크 계열)
    {"article": "NovaTech, 제조 대기업과 3년 장기 공급 계약. ChatFlow는 같은 입찰에서 탈락."},
    {"article": SAMPLE},  # 경쟁사 언급 없는 기사 → '언급없음'
]
for a in monitor_v4.batch(ARTICLES_COMP):
    print(f"{a.message}  [{a.channel}]")
    print(f"   경쟁사: {a.competitors or '-'} | 자사 {a.our_position}")
    if a.counter_action:
        print(f"   대응: {a.counter_action}")
