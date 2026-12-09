# %%
print('Hello')

# %%
from langchain_core.runnables import RunnableLambda

def add_one(x):
    return x + 1

r_add = RunnableLambda(add_one)
print(r_add.invoke(3))
print(r_add.batch([1,2,3]))

# %%
from langchain_core.runnables import RunnableLambda

r_add = RunnableLambda(lambda x: x+1)
r_double = RunnableLambda(lambda x: x*2)


chain_a = r_add | r_double
chain_b = r_double | r_add

print(chain_a.invoke(3))
print(chain_b.invoke(3))
print(type(chain_b))

# %%
from langchain_core.runnables import (RunnableLambda,RunnableParallel,RunnablePassthrough)

analyzer = RunnableParallel(
    original = RunnablePassthrough(), 
    upper = RunnableLambda(lambda x:x.upper()),
    length = RunnableLambda(lambda x: len(x)),
)

print(analyzer.invoke("hello"))

# %% [markdown]
# ## 도전 과제
#
# ### 과제 1 (기초, API 키 불필요)
# 문자열을 받아 양쪽 공백 제거 → 대문자 변환 → 끝에 `!` 붙이기

# %%
from langchain_core.runnables import RunnableLambda

r_strip = RunnableLambda(lambda x: x.strip())
r_upper = RunnableLambda(lambda x: x.upper())
r_exclaim = RunnableLambda(lambda x: x + "!")

shout_chain = r_strip | r_upper | r_exclaim

print(shout_chain.invoke("  hello world  "))

# %% [markdown]
# ### 과제 2 (중급, API 키 불필요)
# 숫자 리스트를 받아 합계, 평균, 최댓값을 한 번에 딕셔너리로 반환

# %%
from langchain_core.runnables import RunnableLambda, RunnableParallel

stats = RunnableParallel(
    total = RunnableLambda(lambda x: sum(x)),
    average = RunnableLambda(lambda x: sum(x) / len(x)),
    max = RunnableLambda(lambda x: max(x)),
)

print(stats.invoke([10, 20, 30]))

# %% [markdown]
# ### 과제 3 (심화, API 키 필요)
# 주제 하나를 넣으면 ① 한 줄 설명과 ② 관련 키워드 3개를 동시에 만들어 딕셔너리로 반환

# %%
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from langchain_openai import ChatOpenAI

load_dotenv()  # .env 파일의 API키 불러오기

model = ChatOpenAI(model="gpt-4o-mini")
parser = StrOutputParser()

summary_prompt = ChatPromptTemplate.from_template("{topic}을(를) 한 줄로 설명해줘")
keywords_prompt = ChatPromptTemplate.from_template(
    "{topic}과(와) 관련된 핵심 키워드 3개를 쉼표로 구분해서 키워드만 알려줘"
)

# 같은 입력 {"topic": ...}이 두 체인에 동시에 들어가고, 결과가 딕셔너리로 합쳐짐
topic_chain = RunnableParallel(
    summary=summary_prompt | model | parser,
    keywords=keywords_prompt | model | parser,
)

print(topic_chain.invoke({"topic": "머신러닝"}))
