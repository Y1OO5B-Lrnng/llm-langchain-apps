# %% [markdown]
# ##  4. Q&A 챗봇 실습 (LCEL)
#
# 앞서 배운 **프롬프트 설계**와 **LCEL 파이프라인 구성법**을 직접 활용하여  
# “질문 → 답변” 형태의 **Q&A 챗봇**을 완성해보세요.
#
# 단순히 모델을 호출하는 것이 아니라, **프롬프트 구조를 설계**하고 **출력 파서를 연결**하며  
#  **LCEL 문법(| 연산자)** 을 이용해 **체인형 파이프라인**을 구성해야 합니다.
#
# ##### 실습 시나리오
# > 당신은 **AI Q&A 챗봇 개발자**입니다.  
# > 사용자가 “기술 관련 질문”을 하면, 챗봇은 **요약 + 예시 + 비유 설명**을 포함한 답변을 하도록 만들어야 합니다.  
# > (예: “REST API란?”, “클라우드 컴퓨팅이 뭐야?”, “RAG는 어떤 구조야?” 등)
#
# 즉, 단순한 정의를 넘어 “무엇인지 + 왜 중요한지 + 예시” 를 한 번에 설명하는 챗봇을 설계하세요.
#
# **과제 요구사항**
#
# 1. **`ChatPromptTemplate`** 을 사용해 아래 구조의 프롬프트를 직접 설계하세요.
#    - `system`: 챗봇의 역할 정의  
#      (예: “너는 기술 개념을 쉬운 비유와 예시를 섞어서 설명하는 AI 선생님이야.”)
#    - `user`: 사용자의 질문을 `{question}` 변수로 전달
#
# 2. **`ChatOpenAI`** 모델을 연결하세요.  
#    - 모델: `"gpt-5-nano"`  
#    - `temperature=0.7` (조금 창의적인 답변 유도)
#
# 3. **`StrOutputParser`** 를 사용하여 결과를 문자열로 출력하세요.
#
# 4. **LCEL 문법**으로 체인을 완성하세요.  
#    예:  
#    ```python
#    chain = prompt | llm | parser
#    ```
# 5. 실행해보고 답변이 지나치게 딱딱하거나 비유나 예시가 부족하면 Prompt를 직접 수정하면서 성능을 조정해보세요.

# %%
### 여기에 과제 요구 사항을 작성하세요
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()  # .env 에 저장해 둔 OPENAI_API_KEY 를 환경변수로 로드

# 1. 모델 선언 (temperature=0.7 → 비유·예시 표현이 조금 더 자유로워짐)
llm = ChatOpenAI(model="gpt-5-nano", temperature=0.7)

# 2. 프롬프트 설계
# - System: 챗봇의 역할 + 답변 형식(① 정의 ② 이유 ③ 예시)을 고정
# - User: 사용자의 질문을 {question} 변수로 전달
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "너는 기술 개념을 쉬운 비유와 예시를 섞어서 설명하는 AI 선생님이야. "
     "전문 용어가 나오면 반드시 풀어서 설명하고, 사전식으로 딱딱하게 답하지 마.\n"
     "답변은 항상 아래 세 단계 구조를 그대로 지켜서 작성해.\n"
     "① **정의**: 그것이 무엇인지 한두 문장으로 정리\n"
     "② **이유(중요성)**: 왜 필요한지, 실무에서 어디에 쓰이는지 설명\n"
     "③ **쉬운 예시**: 일상생활에서 찾을 수 있는 비유를 하나 들어 초보자도 이해하도록 설명\n"
     "친근한 존댓말을 쓰고, 각 항목은 줄바꿈으로 구분해줘."),
    ("user", "{question}")
])

# 3. 출력 파서 (응답 객체에서 텍스트만 추출)
parser = StrOutputParser()

# 4. LCEL 파이프라인 구성 (Prompt → LLM → Parser)
chain = prompt | llm | parser

# 5. 실행
question = "REST API란?"
answer = chain.invoke({"question": question})

print(f"🧠 질문 : {question}\n")
print(f"💬 답변 :\n{answer}")
