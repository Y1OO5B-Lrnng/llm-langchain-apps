# %% [markdown]
# (1105) 텍스트·표·이미지 요약

# %%
# 0. API 키 불러오기
import os
import time
import pickle
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

# 0-1. .env 파일에서 API 키를 불러옵니다
load_dotenv(PROJECT_ROOT / ".env", override=True)  # .env 수정 후 다시 실행해도 새 키로 교체
openai_api_key = os.getenv("OPENAI_API_KEY")

if not openai_api_key:
    raise ValueError("OpenAI API 키가 없습니다. .env 파일을 확인하세요.")

print("API 키 로드 완료:", openai_api_key[:7] + "..." + openai_api_key[-4:])

# %%
# 1. (1104) 추출 결과 복원 — FileNotFoundError 나면 (1104) 마지막 저장 셀부터 실행
# ⌨️ 1-1. PROJECT_ROOT / "data" / "processed" / "extracted.pkl" 경로를 pkl_path 에 담습니다.
processed_dir = PROJECT_ROOT / "data" / "processed"  # 마지막 summaries.pkl 저장 셀에서 사용
pkl_path = processed_dir / "extracted.pkl"

# ⌨️ 1-2. 파일을 바이너리 읽기 모드("rb")로 열어 pickle.load 로 data 에 불러옵니다.
with open(pkl_path, "rb") as f:
    data = pickle.load(f)

# ⌨️ 1-3. data 딕셔너리에서 texts, tables, texts_2k_token 을 꺼냅니다.
texts = data["texts"]
tables = data["tables"]
texts_2k_token = data["texts_2k_token"]

# ⌨️ 1-4. 각 리스트의 개수를 출력합니다.
print(f"texts 개수: {len(texts)}")
print(f"tables 개수: {len(tables)}")
print(f"texts_2k_token 개수: {len(texts_2k_token)}")

# ⌨️ 1-5. 지난 시간에 이미지를 저장한 폴더를 figures_dir 로 잡고 존재 여부를 출력합니다.
figures_dir = PROJECT_ROOT / "data" / "figures"
print(f"figures_dir 존재 여부: {figures_dir.exists()}")

# %%
# 2. 요약 체인 구성
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


def generate_text_summaries(texts, tables, summarize_texts=False):
    """
    텍스트 및 표 데이터를 요약하여 검색에 활용할 요약본을 생성합니다.

    texts          : 텍스트 리스트
    tables         : 표 리스트
    summarize_texts: 텍스트 요약을 활성화할지 여부
    """

    # 2-1. Prompt 한국어 버전
    prompt_text_kor = """당신은 표와 텍스트를 요약하여 검색에 활용할 수 있도록 돕는 도우미입니다.
이 요약본들은 임베딩되어 원본 텍스트나 표 요소를 검색하는 데 사용될 것입니다.
주어진 표나 텍스트의 내용을 검색에 최적화된 간결한 요약으로 작성해주세요.
요약할 표 또는 텍스트: {element}"""

    # 2-2. Prompt 영어 버전 (한국어 결과가 부정확할 때 교체)
    # prompt_text_eng = """You are an assistant tasked with summarizing tables and text for retrieval.
    # These summaries will be embedded and used to retrieve the raw text or table elements.
    # Give a concise summary of the table or text that is well optimized for retrieval.
    # Table or text: {element}"""

    prompt = ChatPromptTemplate.from_template(prompt_text_kor)

    # 2-3. 모델: gpt-4o-mini (교재의 gpt-4 대신 저렴하고 빠른 최신 모델)
    model = ChatOpenAI(temperature=0, model="gpt-4o-mini")

    # 2-4. 요약 체인 = 입력 포장 + 프롬프트 + LLM + 출력 파서
    summarize_chain = {"element": lambda x: x} | prompt | model | StrOutputParser()

    text_summaries = []
    table_summaries = []

    # 2-5. 텍스트 요약을 활성화한 경우
    if texts and summarize_texts:
        text_summaries = summarize_chain.batch(texts, {"max_concurrency": 5})
    # 2-6. 텍스트 요약을 사용하지 않는 경우 원본을 그대로 사용
    elif texts:
        text_summaries = texts

    # 2-7. 표 데이터 요약
    if tables:
        table_summaries = summarize_chain.batch(tables, {"max_concurrency": 5})

    return text_summaries, table_summaries


print("generate_text_summaries 정의 완료")

# %%
# 3. API 비용 발생 — 반복 실행 주의
start = time.time()

text_summaries, table_summaries = generate_text_summaries(
    texts_2k_token, tables, summarize_texts=True
)

print(f"요약 완료 — {time.time() - start:.1f}초 소요")
print("텍스트 요약 수:", len(text_summaries))
print("표 요약 수    :", len(table_summaries))

# %%
print("=" * 70)
print("[원본] texts_2k_token[0] — 앞 300자")
print("=" * 70)
print(texts_2k_token[0][:300])
print()

print("=" * 70)
print("[요약] text_summaries[0]")
print("=" * 70)
print(text_summaries[0])
print()

# %%
# 4. 요약 압축률 (원본 대비 요약 길이)
orig = len(texts_2k_token[0])
summ = len(text_summaries[0])
print(f"압축률: {orig}자 → {summ}자 ({summ / orig * 100:.1f}%)")

# %%
# 5. table_summaries 가 비어 있다면
if table_summaries:
    # print(f"표 요약 {len(table_summaries)}건 생성됨")
    # print("[표 요약 예시]")
    # print(table_summaries[0])
    for i, summary in enumerate(table_summaries[:3]):
        print('='*60)
        print(f"[표 요약 {i+1}]")
        print('='*60)
        print(summary)
        print()
else:
    print("표 요약이 비어 있습니다. 아래를 확인하세요.")
    print("  1) 4교시에서 strategy='hi_res' 를 넣었는가?")
    print("  2) PDF를 열어 표가 '진짜 표'인지, '그림으로 그린 표'인지 확인했는가?")
    print("     → 그림으로 된 표는 이미지로 추출되며, 6교시 이미지 요약이 처리합니다.")
    print("둘 다 해당하지 않으면 정상입니다. 그대로 진행하세요.")

# %%
# 6. Base64 인코딩
import base64
import json

import requests
from IPython.display import Image, display
from langchain_core.messages import HumanMessage


def encode_image(image_path):
    """이미지를 base64 문자열로 변환"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


image_files = sorted(
    f for f in figures_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")
)
sample_b64 = encode_image(image_files[0])

print("원본 파일:", image_files[0].name)
print("문자열 길이:", len(sample_b64), "자")
print("앞 100자 :", sample_b64[:100])

# %%
# 7. OpenAI 모델로 이미지 요약
def image_summarize(img_base64, prompt):
    """이미지 요약 생성"""
    # 7-1. 교재의 gpt-4-vision-preview는 지원 종료 → 비전 기능이 있는 gpt-4o-mini 사용
    chat = ChatOpenAI(model="gpt-4o-mini", max_tokens=1024)

    msg = chat.invoke(
        [
            HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        # 7-2. 'data:image/jpeg;base64,' 접두사 필수
                        "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"},
                    },
                ]
            )
        ]
    )
    return msg.content

# %%
# 7-3. 이미지 1장으로 먼저 테스트 (API 1회 호출)
test_prompt = """You are an assistant tasked with summarizing images for retrieval.
These summaries will be embedded and used to retrieve the raw image.
Provide a concise summary of the image that is well optimized for retrieval.
The summary should be written in Korean (Hangul)."""

print(image_summarize(sample_b64, test_prompt))

# %%
# 7-4. (선택) LLaVA 모델로 이미지 요약
# Ollama 실행 + `ollama pull llava:7b` 가 되어 있어야 동작합니다
def image_summarize_llava(img_base64, prompt):
    """LLaVA를 사용하여 이미지 요약 생성"""
    payload = {
        "model": "llava:7b",
        "prompt": prompt,
        "images": [img_base64],
    }

    response = requests.post("http://localhost:11434/api/generate", json=payload)
    print("Status Code: ", response.status_code)

    if response.status_code == 200:
        try:
            # 7-5. 스트리밍 응답을 줄 단위로 이어 붙임
            full_response = ""
            for line in response.iter_lines():
                if line:
                    json_line = json.loads(line)
                    if "response" in json_line:
                        full_response += json_line["response"]
            print(full_response)
            return full_response
        except json.JSONDecodeError as e:
            return f"JSON 파싱 오류: {str(e)}\n응답 내용: {response.text}"
    else:
        return f"Error: {response.status_code}, {response.text}"

# %%
# 8. 폴더 내 전체 이미지 요약
def generate_img_summaries(path):
    """
    이미지의 요약과 Base64 인코딩 문자열을 생성
    path: Unstructured에 의해 추출된 이미지 폴더 경로
    """
    img_base64_list = []   # Base64로 인코딩된 이미지
    image_summaries = []   # 이미지 요약

    prompt_kor = """You are an assistant tasked with summarizing images for retrieval.
These summaries will be embedded and used to retrieve the raw image.
Provide a concise summary of the image that is well optimized for retrieval.
The summary should be written in Korean (Hangul)."""

    for img_file in sorted(os.listdir(path)):
        if img_file.endswith((".jpg", ".png", ".jpeg")):
            img_path = os.path.join(path, img_file)
            base64_image = encode_image(img_path)
            img_base64_list.append(base64_image)
            image_summaries.append(image_summarize(base64_image, prompt_kor))
            # image_summaries.append(image_summarize_llava(base64_image, prompt_kor))  # LLaVA 사용 시

    return img_base64_list, image_summaries

# %%
# 8-1. API 비용 발생 — 이미지 수에 비례
start = time.time()

img_base64_list, image_summaries = generate_img_summaries(str(figures_dir))

print(f"이미지 요약 완료 — {time.time() - start:.1f}초 소요")
print("요약된 이미지 수:", len(image_summaries))
print(image_summaries[0])

# %%
# 9. 그림과 요약문을 나란히 놓고 육안 검증
for i, (img_file, summary) in enumerate(zip(image_files[:3], image_summaries[:3])):
    print("=" * 70)
    print(f"[{i}] {img_file.name}")
    print("=" * 70)
    display(Image(filename=str(img_file), width=450))
    print("요약:", summary)
    print()

# %%
# 10. 토큰 사용량 (추정)
import tiktoken

enc = tiktoken.encoding_for_model("gpt-4o-mini")

input_tokens = sum(len(enc.encode(t)) for t in texts_2k_token + tables)
output_tokens = sum(len(enc.encode(s)) for s in text_summaries + table_summaries)

print(f"입력 : {input_tokens:,} 토큰")
print(f"출력 : {output_tokens:,} 토큰")
print(f"합계 : {input_tokens + output_tokens:,} 토큰")
print("이미지:", len(image_summaries), "장")
print()
print("※ 실제 비용 = 토큰 수 x 단가. 단가는 OpenAI 공식 가격 페이지에서 확인하세요.")
print("※ 이미지 토큰은 해상도에 따라 달라지므로 위 수치에 포함되지 않았습니다.")

# %%
# 11. 요약 결과 저장 (다음 단계 검색기 구성에서 사용)
processed_dir.mkdir(parents=True, exist_ok=True)

with open(processed_dir / "summaries.pkl", "wb") as f:
    pickle.dump(
        {
            "text_summaries": text_summaries,
            "table_summaries": table_summaries,
            "image_summaries": image_summaries,
            "img_base64_list": img_base64_list,
        },
        f,
    )

print("저장 완료:", processed_dir / "summaries.pkl")
print("7교시에서 extracted.pkl 과 summaries.pkl 을 함께 불러옵니다.")

# %% [markdown]
#
# ## 생각해 볼 질문
#
# **Q1. 이미지를 왜 굳이 텍스트로 요약할까요? 이미지 그대로 검색하면 안 되나요?**
#
# 답: 질문은 글자로 들어오니까 이미지도 글자로 바꿔놔야 같은 텍스트 임베딩으로 비교가 됨. 이미지 그대로면 질문이랑 맞춰볼 방법이 없음.
#
# **Q2. 요약문만 저장하고 원본은 버리면 어떤 문제가 생길까요?**
#
# 답: 요약은 찾는 용도지 답하는 용도가 X. 원본 버리면 표 숫자나 그림 디테일이 날아가서 LLM이 요약만 보고 대충 답하게 됨. 그래서 요약으로 찾고 원본을 넘겨줘야 함.
#
# **Q3. `max_concurrency`를 100으로 올리면 어떤 일이 벌어질까요?**
#
# 답: 요청이 한꺼번에 몰려서 RateLimitError(429). 빨라지는 게 아니라 실패, 재시도하느라 느려지짐, 반복 실행으로 비용만 나감. 5 정도가 적당.
