# %% [markdown]
# # LLM 기초· OpenAI API 활용 평가지 답안
# 성명: Y1OO5B

# %% [markdown]
# ### Part 1. 객관식 10문항
# 1. ②
# 2. ③
# 3. ③
# 4. ①
# 5. ②
# 6. ③
# 7. ②
# 8. ②
# 9. ①
# 10. ③

# %% [markdown]
# ### Part 2. 주관식 (서술형 1~5번)
#
# 문항 1-1. 토큰은 LLM이 텍스트를 읽고 쓰는 기본 단위로, 마치 단어를 조립하는 '레고 블록 조각'과 같음.
#
# 문항 1-2. 영어는 보통 단어 하나가 1개의 토큰으로 계산되지만, 한글은 형태소나 글자 단위로 더 잘게 쪼개져 동일 분량이라도 영문에 비해 더 많은 토큰을 소모함.
#
# 문항 2-1. 프롬프트에 '3줄 이내로 요약해 줘'라고 명확히 지시하거나 max_tokens 값을 제한함.
#
# 문항 2-2. 출력 토큰이 입력 토큰보다 4배 비싸므로, 결과물의 길이를 통제하는 것이 비용 절감에 가장 직관적이고 효과적임.
#
# 문항 3-1. temperature = 1.2 -> 0 으로 변경 / max_tokens = 500 -> 10 정도로 낮게 변경함.
#
# 문항 3-2. 분류 작업은 일관성이 중요해 무작위성(temperature)을 없애야 하며, 단답 출력이므로 불필요한 비용 낭비(max_tokens)를 막아야 함.
#
# 문항 4-1. 후보 B가 실무에 더 적합함.
#
# 문항 4-2. 후보 A에는 첫째, 구체적인 3줄/항목별 출력 형식 지정이 없음. 둘째, 환각 방지를 위한 '추측 금지' 제약 조건이 없음.
#
# 문항 5-1. 역할(Role), 규칙/제약 조건(Rules), 출력 형식(Output Format)임.
#
# 문항 5-2. 역할은 어조를, 규칙은 오작동(금지행동) 방지를, 출력 형식은 일관된 결과물을 보장하기 위해 필요함.

# %%
# 문항 6.
from openai import OpenAI
client = OpenAI()

response = client.chat.completions.create(
    model='gpt-4o-mini', 
    messages=[
        {'role': 'user', 'content': 'RAG가 무엇인가요?'} 
    ]
)
print(response.choices[0].message.content) 

# %%
# 문항 7. 
from openai import OpenAI
client = OpenAI()

messages = [
    {'role': 'system', 'content': '당신은 사용자의 이름을 기억하는 친절한 비서입니다.'}, 
    {'role': 'user', 'content': '제 이름은 홍길동입니다.'}, 
    {'role': 'assistant', 'content': '안녕하세요, 홍길동님!'}, 
    {'role': 'user', 'content': '제 이름이 뭐였죠?'} 
]

response = client.chat.completions.create(
    model='gpt-4o-mini',
    messages=messages
)
print(response.choices[0].message.content)

# %%
# 문항 8.
from openai import OpenAI
client = OpenAI()

def classify_inquiry(text: str) -> str:
    messages = [
        {'role': 'system', 'content': '주어진 고객 문의를 결제/배송/환불/기타 중 하나로만 분류하여 출력하세요.'},
        {'role': 'user', 'content': text},
    ]
    response = client.chat.completions.create(
        model='gpt-4o-mini',
        messages=messages,
        temperature=0,    
        max_tokens=10   
    )
    return response.choices[0].message.content

test_cases = [
    '어제 주문했는데 카드 결제가 두 번 되었어요.',
    '택배가 일주일째 안 와요.',
    '사이즈가 안 맞아서 반품하고 싶어요.',
    '영업시간이 어떻게 되나요?',
]

for case in test_cases:
    print(f'문의: {case} => 분류: {classify_inquiry(case)}')

# 애매한 문의: '어제 주문했는데 카드 결제가 두 번 되었어요.' (결제와 환불의 경계에 있어 프롬프트 보완이 필요할 수 있음)

# %%
# 문항 9. 
from openai import OpenAI
client = OpenAI()

def get_startup_names(temp):
    response = client.chat.completions.create(
        model='gpt-4o-mini',
        messages=[{'role': 'user', 'content': 'AI 스타트업 이름 3개를 지어주세요'}],
        temperature=temp
    )
    return response.choices[0].message.content

print('=== Temperature: 0 ===')
print(get_startup_names(0))
print(get_startup_names(0))

print('\n=== Temperature: 1.2 ===')
print(get_startup_names(1.2))
print(get_startup_names(1.2))

# %% [markdown]
# [문항 9 관찰 결과]
#
# temperature=0일 때는 여러 번 호출해도 일관되고 예측 가능한 똑같은 이름이 나오지만,
# temperature=1.2일 때는 매 호출마다 완전히 다르며 창의적이고 예상 밖의 독특한 이름들이 생성됩니다.
