# %% [markdown]
# # (1110) FashionRAG 추가 과제
#
# `(1110)FashionRAG_멀티모달RAG_수업.ipynb`(이하 수업 노트북)의 Part 6부터 끝까지(실습 1~4, 확인 퀴즈, 정리, 더 나아가기)를 복사해 온 파일. 수업 노트북에도 같은 셀이 그대로 남아 있음.
#
# ## 수업 노트북과 연결되는 방식
#
# - 노트북끼리는 변수를 공유하지 않음. 노트북마다 커널이 따로라서, 수업 노트북에서 만든 `image_vdb`, `query_db` 같은 이름이 이 파일에는 없음.
# - 그래서 바로 아래 **[준비] 셀**이 수업 노트북 파일을 읽어서 필요한 셀만 이 커널에서 다시 실행함. 함수 코드를 여기로 복사하지 않았으므로 수업 노트북을 고치면 [준비]를 다시 돌려야 반영됨 (VS Code에서 저장한 내용 기준).
# - [준비]가 실행하는 셀: [1] 임포트 → [2] API 키 → [3] 설정값 → [4] 보조 함수 → [5]·[6] 데이터셋 → [8]·[9] 벡터 DB → [10] 검색 함수 → [12] 번역 체인 → [13] 비전 체인 → [14] 파이프라인
# - 실행하지 않는 셀: [환경] 설치, [7] 미리보기, [11] 검색 테스트, [15] 실행해 보기, [16] 대화형 모드 (결과 출력이나 API 호출만 하는 셀)
#
# | 실습 | 쓰는 이름 | 만들어지는 수업 노트북 셀 |
# |---|---|---|
# | 실습 1 검색 개수 | `query_db`, `print_results`, `image_vdb` | [10], [9] |
# | 실습 2 이미지로 검색 | `image_vdb.query(query_uris=...)`, `image_files`, `DATASET_FOLDER`, `print_results` | [9], [6], [3], [10] |
# | 실습 3 페르소나 | `ChatPromptTemplate`, `ChatOpenAI`, `StrOutputParser`, `VISION_MODEL`, `GEMINI_BASE_URL`, `GEMINI_API_KEY`, `translate`, `format_prompt_inputs`, `query_db` | [1], [2], [3], [12], [13], [10] |
# | 실습 4 거리 필터 | `query_db`, `image_vdb` | [10], [9] |
# | 확인 퀴즈 | 수업 노트북 Part 0~5 내용 (나의 메모 참고) | [4], [7], [11], [13], [16] 아래 메모 |
#
# ## 시작 전 확인
#
# - 이 파일은 수업 노트북과 **같은 폴더**(`C:\workspaces\fashionRAG-assistant`)에 있어야 함. [3]의 `BASE_DIR = os.getcwd()`가 현재 폴더 기준이라서.
# - `fashion_dataset`(이미지 500장), `img_vdb`(벡터 500개)가 이미 있으면 다시 받거나 임베딩하지 않음. 지웠으면 [준비]가 다시 만들고 몇 분 걸림.
# - `.env`에 `GEMINI_API_KEY`가 있어야 함 (Google AI Studio에서 무료 발급). 커널은 수업 노트북과 같은 `.venv` (Python 3.11.9).
#
# ## 순서
#
# 1. 커널 선택 → [준비] 실행. CLIP 로딩 때문에 30초 정도 걸리고, [12]의 번역 테스트 때문에 Gemini 호출이 1번 일어남.
# 2. 실습 1~4의 TODO 채우고 실행. 실습 셀은 TODO가 비어 있으면 오류가 나도록 되어 있음 (`raises-exception` 태그라 "전체 실행"이 멈추지는 않음).
# 3. 퀴즈 답은 퀴즈 셀 아래 "나의 메모"에.

# %%
# [준비] 수업 노트북의 함수·변수를 이 커널에 불러오기
import json

CLASS_NB = "(1110)FashionRAG_멀티모달RAG_수업.ipynb"
NEED = ["[1]", "[2]", "[3]", "[4]", "[5]", "[6]", "[8]", "[9]", "[10]", "[12]", "[13]", "[14]"]

with open(CLASS_NB, encoding="utf-8") as f:
    class_cells = [c for c in json.load(f)["cells"] if c["cell_type"] == "code"]  # class_cells 변수에. 수업 노트북 셀 중 코드 셀만 담음

for tag in NEED:
    cell = [c for c in class_cells if any(l.startswith(f"# {tag} ") for l in "".join(c["source"]).splitlines())]  # 줄 맨 앞이 "# [N] "인 셀 찾음
    assert len(cell) == 1, f"수업 노트북에서 {tag} 셀을 못 찾음 (셀 제목 줄을 고쳤는지 확인)"
    print(f"===== 수업 노트북 {tag} 실행")
    result = get_ipython().run_cell("".join(cell[0]["source"]))  # 지금 커널에서 그 셀 코드를 그대로 실행
    if not result.success:
        raise RuntimeError(f"수업 노트북 {tag} 셀에서 오류 -> 위 메시지 확인")

print("\n준비 완료: image_vdb 항목 수 =", image_vdb.count())

# %%
# Part 6. 실습 문제
# [실습 1] 검색 개수 바꾸기
# "a black leather jacket" 과 비슷한 이미지 4장을 검색하고 출력해 보세요.
# 힌트: query_db(컬렉션, 검색어, results=개수) / print_results(결과)
ex1_results = query_db(image_vdb, "a black leather jacket", results=4)
print_results(ex1_results)

# %%
# [실습 2] 이미지로 이미지 검색하기 (Image -> Image)
# CLIP 은 이미지와 텍스트가 같은 벡터 공간에 있으므로 '이미지'로도 검색할 수 있습니다.
# Chroma 의 query() 는 query_texts 대신 query_uris(이미지 경로 리스트)를 받을 수 있습니다.
# 첫 번째 이미지를 검색어로 사용
query_image = os.path.join(DATASET_FOLDER, image_files[0])

# TODO: 이미지 경로 '리스트'를 넣으세요
ex2_results = image_vdb.query(query_uris=[query_image], n_results=3, include=["uris", "distances"])

print_results(ex2_results)
# 질문: 1위 결과는 무엇이고, distance 는 얼마인가요? 왜 그럴까요?

# %%
# [실습 3] 페르소나 바꾸기: '예산 친화적(가성비) 스타일리스트' 체인 만들기
# 아래 system 메시지를 '저렴한 아이템으로 비슷한 느낌을 내는 방법을 알려주는 스타일리스트'로 바꿔 보세요.
budget_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a budget-friendly fashion stylist. "
     "Using the provided images as reference, suggest affordable items and simple styling tricks "
     "that recreate a similar look for less. Refer to specific parts of the images. "
     "Answer conversationally and use markdown for emphasis."),
    ("user", [
        {"type": "text", "text": "What are some ideas for styling {user_query}"},
        {"type": "image_url", "image_url": {"url": "data:{image_mime_1};base64,{image_data_1}"}},
        {"type": "image_url", "image_url": {"url": "data:{image_mime_2};base64,{image_data_2}"}},
    ]),
])
# TODO: budget_prompt | 모델 | 파서 로 체인을 완성하세요
budget_chain = budget_prompt | ChatOpenAI(model=VISION_MODEL, base_url=GEMINI_BASE_URL, api_key=GEMINI_API_KEY, temperature=0.0) | StrOutputParser()

q = translate("출근룩으로 입을 니트", "English")
inputs = format_prompt_inputs(query_db(image_vdb, q), q)
display(Markdown(translate(budget_chain.invoke(inputs), "Korean")))

# %%
# [실습 4] 거리 임계값(threshold) 필터
# 너무 동떨어진 사진은 LLM 에 보내지 않는 것이 좋습니다.
# 검색 결과 중 distance 가 기준값 '이하'(=충분히 비슷한)인 결과만 남기는 함수를 완성하세요.
def filter_by_distance(results, max_distance):
    kept = []
    for rid, uri, dist in zip(results["ids"][0], results["uris"][0], results["distances"][0]):
        if dist <= max_distance:            # TODO: 조건을 작성하세요
            kept.append((rid, uri, dist))
    return kept

r = query_db(image_vdb, "a person wearing sunglasses", results=5)
print("전체 거리:", [round(d, 3) for d in r["distances"][0]])
print("필터 결과:", filter_by_distance(r, max_distance=1.5))

# %%
# 확인 퀴즈
    # 1. CLIP 으로 텍스트로 이미지를 검색할 수 있는 이유는 무엇인가요?
    # 2. Chroma 에서 distance 값이 작을수록 의미하는 것은?
    # 3. 이미지를 Gemini 비전 모델에 보낼 때 base64 로 인코딩하는 이유는?
    # 4. load_dataset(..., streaming=True)를 쓰면 무엇이 좋아지나요?
    # 5. 원본 스크립트를 노트북으로 옮겼을 때 __file__에서 에러가 나는 이유는?
    # 6. FashionRAG 에서 번역을 두 번(질문, 답변) 하는 이유는?
    # 7. LCEL 에서 prompt | model | parser 각 단계의 출력 타입을 순서대로 적어 보세요.
# (답을 아래 메모 칸에 적어 보세요)

# %% [markdown]
# - 정리
#
#   | 오늘 배운 것 | 핵심 한 줄 |
#   |---|---|
#   | 멀티모달 RAG | 이미지를 검색해서 비전 LLM 의 근거로 사용 |
#   | CLIP | 텍스트와 이미지를 같은 벡터 공간에 → 텍스트로 이미지 검색 |
#   | Chroma | `embedding_function` + `data_loader` 로 경로만 넣으면 임베딩·저장 자동 |
#   | LCEL | `prompt \| model \| parser`, `invoke(dict)` |
#   | 비전 입력 | `{"type": "image_url", "image_url": {"url": "data:<MIME>;base64,..."}}` |

# %%
# 더 나아가기
    # 다국어 CLIP(예: xlm-roberta-base-ViT-B-32)을 쓰면 번역 없이 한국어로 바로 검색 가능
    # 메타데이터 필터: Fashionpedia 의 의류 카테고리를 metadatas로 저장해 where={"category": "dress"}로 필터 검색
    # 대화 기억: RunnableWithMessageHistory로 이전 질문 맥락 유지
    # 웹 UI: Gradio / Streamlit 으로 ask_fashion_rag()를 감싸 웹 데모 만들기
