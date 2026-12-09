# llm-langchain-apps

> LLM 단원 (백엔드 이전) · 2026-10-07
> 실습 원본: [thatzcool/langchain-web-chatbot](https://github.com/thatzcool/langchain-web-chatbot), Slack으로 받은 노트북과 zip (rag-parser, 멀티모달 RAG 연습본, FashionRAG, Streamlit)
> 함께 본 저장소 (내 작업 없음): [thatzcool/ai_agent_chatbot_system](https://github.com/thatzcool/ai_agent_chatbot_system)

- LangChain으로 프롬프트, 메모리, Tool Calling, RAG, 멀티모달 RAG를 차례로 만들고 Gradio, Streamlit 화면까지 붙인 LLM 실습.
- LLM을 한 번 부르는 코드에서 시작해, 문서를 찾아 근거로 답하는 챗봇과 이미지를 검색해 답하는 앱까지 직접 이어 보는 것이 목표.

## 폴더 구조

노트북(.ipynb)은 VS Code에서 셀 단위로 돌릴 수 있는 `# %%` 형식 .py로 바꿔 올림. 마크다운 셀은 `# %% [markdown]` 아래 주석, 출력은 뺌.

| 폴더 | 실습 내용 |
|---|---|
| labs_y1oo5b/langchain_web_chatbot/DayN | • `[Day1_3]`~`[Day1_7]`: CLI 페르소나 챗봇, 메모리와 `session_id`, Gradio 웹 UI, 스트리밍, AI 학습 튜터<br>• `ToolCalling_실무용_과제`: 쇼핑몰 상담, 회의실 예약, 매출 분석 에이전트로 도구 호출 → 실행 → 응답 반복<br>• `sequential_chain.py`: LCEL로 해외 고객 문의를 번역 → 요약 → 긴급도 → 답장 6단계 처리<br>• `과제_고객VOC분석`: Pydantic 구조화 출력, 전화번호 가리기<br>• `[Day5_1]`, `[Day5_2]`, `[Day5_과제]`: RAG 개념, 사내규정 문서 불러오기와 쪼개기, 도서관 책봇<br>• `[Day6_1]`: Retriever와 LCEL로 RAG 체인<br>• `hello_langgraph`: State, Node, Edge 2단계 그래프<br>• `[Day8_1]` 3개: 표 추출, 청킹, 검색 분리, 멀티모달 (비텍스트 RAG)<br>• `종합실습_소득세법_멀티RAG챗봇_워크북`: 소득세법 RAG + 세금 계산 + 라우터 + LangGraph + Gradio |
| labs_y1oo5b/langchain_web_chatbot/과제 | • `lesson01_QnA챗봇_LCEL`: 첫 수업 Q&A 챗봇 실습. system 메시지로 정의, 이유, 쉬운 예시 3단계 답을 고정하고 `prompt \| llm \| parser`로 연결<br>• `Day1_Lesson1_Test`: LLM 기초 평가지 답안<br>• `Lesson1006_Practice`, `실습_이력서`: OutputParser와 Pydantic 파이프라인<br>• `도전과제_D1-4`: 페르소나 챗봇 통합본<br>• `실습_뉴스모니터링`: 뉴스 분류, 요약 구조화 출력<br>• `test`: `RunnableLambda`의 `invoke`, `batch` |
| labs_y1oo5b/rag_parser | • `check_pdf_type.py`: 텍스트 PDF인지 스캔본인지 판별<br>• `step1_parse.py`: unstructured로 PDF를 Element로 분해하고 품질 점검<br>• `step2_langchain.py`, `main.py`: `UnstructuredLoader`로 LangChain Document 받기<br>• `test_key.py`: `.env` 키 읽기 확인 |
| labs_y1oo5b/multimodal_rag | • `01_데이터추출__연습본`: unstructured `partition_pdf`(hi_res)로 PDF를 텍스트, 표, 이미지로 나누고 2000토큰씩 분할<br>• `02_요약생성__연습본`: 텍스트, 표 요약 체인(`batch`, `max_concurrency`)과 비전 모델 이미지 요약<br>• `03_임베딩_최종체인_연습`: `MultiVectorRetriever`로 요약은 Chroma, 원본은 docstore에 같은 `doc_id`로 넣고 멀티모달 최종 체인, 텍스트만 RAG와 Before/After 비교<br>• `모닝학습_데이터추출_시험`: 01을 주석만 보고 처음부터 다시 짠 시험 답안 |
| labs_y1oo5b/fashion_rag | • `FashionRAG_멀티모달RAG_수업`: CLIP + Chroma로 패션 사진 500장 검색, 번역 체인 + 비전 체인으로 스타일 조언<br>• `FashionRAG_추가과제`: 검색 개수, 이미지로 이미지 검색, 가성비 스타일리스트 페르소나, 거리 필터, 확인 퀴즈<br>• `prepare_data.py`: Fashionpedia 앞 30장만 받기 |
| labs_y1oo5b/streamlit_assistant | • `FashionRAG_Streamlit_수업`: Streamlit rerun, `session_state`, `cache_resource`, `form`<br>• `fashion_rag_core.py`(주방: 검색, LLM 호출) + `app.py`(홀: 화면)<br>• `app_practice.py`: OpenAI 없이 CLIP만으로 검색하는 앱 (슬라이더, 검색 기록)<br>• `hello_app.py`: rerun 체험 |

### 폴더 사이 관계

코드 의존 (실선: import·파일 읽기, 굵은 선: 같은 코드 옮김)

```mermaid
flowchart LR
    subgraph LC["langchain_web_chatbot"]
        D1["Day1_3~7<br>프롬프트, 메모리, Gradio"] ==> D5["Day5, Day6<br>RAG, Retriever"] ==> D8["Day8_1<br>비텍스트 RAG"] ==> W["종합실습 워크북"]
        TC["ToolCalling 과제"] ==> W
        LG["hello_langgraph"] ==> W
    end
    RP["rag_parser<br>unstructured 파싱"] ==>|문서 파싱| D8
    subgraph MM["multimodal_rag"]
        M1["01 데이터추출"] -->|extracted.pkl| M2["02 요약생성"] -->|summaries.pkl| M3["03 임베딩, 최종체인"]
        M1 -->|extracted.pkl| M3
        MT["모닝학습 시험"] ==>|01을 다시 짬| M1
    end
    subgraph FR["fashion_rag"]
        FC["멀티모달RAG_수업"]
        FH["추가과제"] -->|수업 노트북 셀을 읽어 실행| FC
    end
    subgraph ST["streamlit_assistant"]
        AP["app.py"] --> CORE["fashion_rag_core.py"]
        APP2["app_practice.py"] --> CORE
        SN["Streamlit_수업"]
    end
    FC ==>|함수를 주방 파일로 옮김| CORE
```

실행할 때 접속 (점선 라벨: 포트)

```mermaid
flowchart LR
    NB["노트북 셀 (VS Code)"] --> OA["OpenAI API"]
    NB -->|fashion_rag| GE["Gemini API"]
    NB --> FA[("FAISS, Chroma<br>메모리, 로컬 폴더")]
    G["Gradio 셀"] -.->|7860| B["브라우저"]
    S["streamlit run app.py"] -.->|8501| B
    S --> CH[("img_vdb<br>Chroma")]
    S --> OA
    P2["streamlit run app_practice.py"] --> CH
```

- 폴더끼리 서로 import하지 않음. streamlit_assistant만 `app.py`가 같은 폴더의 `fashion_rag_core.py`를 import함.
- `FashionRAG_추가과제`는 첫 셀이 `(1110)FashionRAG_멀티모달RAG_수업.ipynb` 파일을 읽어 셀을 다시 실행하는 구조. 이 저장소에는 .py로 바뀌어 있어서 그대로는 안 돌고, 원래 노트북과 같은 폴더에서 돌려야 함.
- 데이터는 올리지 않음 (아래 실행 방법).

## 이론 요약

(맞는 용어 계층도 아티팩트가 아직 없음. 만들면 제목에 링크)

### 프롬프트와 LLM 호출

- `ChatOpenAI(model=..., temperature=...)`로 모델을 만들고 `invoke`로 부름
    - `base_url`, `api_key`를 주면 OpenAI 호환 API도 같은 래퍼로 부름. fashion_rag는 Gemini 무료 API(`gemini-3.5-flash`)를 이렇게 씀
    - temperature가 0에 가까우면 같은 입력에 거의 같은 답. 분류, 번역처럼 정답에 가까운 출력에 씀
- `ChatPromptTemplate.from_messages([("system", ...), ("human", "{question}")])`
    - system: 역할과 말투, human: 사용자 입력. `{변수}` 이름이 invoke에 넘기는 dict 키와 다르면 KeyError
- 메모리: `RunnableWithMessageHistory` + `MessagesPlaceholder("history")`
    - `config={"configurable": {"session_id": ...}}`가 없으면 ValueError
    - session_id는 대화를 나누는 단위. 잘못 잡으면 다른 사람 대화가 섞임
- 구조화 출력: Pydantic 모델 + `with_structured_output` 또는 `PydanticOutputParser`
    - 답을 문자열이 아니라 정해진 필드(category, urgency, summary)로 받음
- 스트리밍: `stream`으로 글자가 생기는 대로 받아 화면에 바로 보여 줌

### Tool Calling

- 모델이 직접 함수를 실행하는 것이 아니라 "이 도구를 이 인자로 불러 달라"는 요청(tool call)을 돌려줌
    - 코드가 그 함수를 실행하고 결과를 ToolMessage로 다시 넣으면 모델이 최종 답을 만듦
- 도구 스키마: 함수 이름, 설명, 인자 타입. 설명이 모델이 도구를 고르는 근거가 됨
- `tool_choice`로 도구를 꼭 쓰게 하거나 막을 수 있음. 한 번에 여러 도구를 부르는 병렬 호출도 있음
- 에이전트 루프: tool call이 없을 때까지 호출 → 실행 → 응답을 반복. 최대 횟수 같은 안전장치를 둠

### RAG와 Retriever

- RAG(Retrieval-Augmented Generation): 질문과 관련된 문서 조각을 먼저 찾아 프롬프트에 넣고 그 근거로 답하게 하는 방식
    - 모델이 모르는 사내 문서, 최신 정보로 답할 수 있고, 근거를 보여 줄 수 있음
- 순서: 문서 불러오기(Loader) → 쪼개기(Splitter, chunk_size와 overlap) → 임베딩 → 벡터 DB 저장 → 질문을 임베딩해 가까운 조각 검색 → 프롬프트에 넣어 답
- Retriever: `vectorstore.as_retriever(search_kwargs={"k": 3})`처럼 "질문 → 문서 조각 목록"을 돌려주는 객체
- 표, 이미지처럼 글이 아닌 내용은 그대로 쪼개면 깨짐 (Day8_1)
    - 표는 따로 뽑아 표 단위로 청킹하고, 검색용 요약과 답변용 원문을 나눠 저장함
- PDF 파싱 (rag_parser)
    - 텍스트 PDF는 글자를 바로 뽑고, 스캔본은 OCR이 필요함
    - unstructured는 문서를 Title, NarrativeText, Table 같은 Element로 나눔. UncategorizedText 비율로 파싱 품질을 봄

### LCEL과 Chain

- LCEL(LangChain Expression Language): `prompt | model | parser`처럼 `|`로 단계를 이어 체인을 만드는 문법
    - 각 단계는 Runnable이라 `invoke`(1개), `batch`(여러 개), `stream`을 똑같이 씀
    - 단계별 출력: prompt → ChatPromptValue, model → AIMessage, StrOutputParser → str
- `RunnablePassthrough`: 입력을 그대로 다음 단계로 넘김. `{"context": retriever, "question": RunnablePassthrough()}`로 RAG 입력을 만듦
- `RunnableLambda`: 일반 함수를 체인 단계로 바꿈
- 순차 체인: 앞 단계 결과를 다음 단계 입력으로 (번역 → 요약 → 답장)
- LangGraph: 상태(State)를 Node 함수들이 차례로 고쳐 가는 그래프. 조건 분기(라우터)나 반복이 필요할 때 씀

### 멀티모달 RAG

- 다중 벡터 검색기(`MultiVectorRetriever`): 요약으로 찾고 원본을 넘김
    - `vectorstore`(Chroma)에 요약문 임베딩, `docstore`(InMemoryStore)에 원본 텍스트, 표, base64 이미지를 넣고 같은 `doc_id`로 이음
    - 도서관 색인 카드(요약)로 찾고 서가에서 책(원본)을 꺼내는 구조
- 이미지는 비전 모델로 글 요약을 만들어 텍스트 임베딩으로 검색함. 표는 `infer_table_structure=True`로 뽑힌 것만 표 요약으로 감
- CLIP: 이미지와 설명 글을 같은 벡터 공간에 놓이게 학습한 모델
    - 글 벡터와 가까운 이미지 벡터를 찾으면 텍스트로 이미지 검색이 됨. 영어 위주로 학습돼서 한국어 질문은 번역 후 검색
- Chroma에 `embedding_function`(CLIP)과 `data_loader`를 주면 이미지 경로만 넣어도 임베딩, 저장을 알아서 함
    - distance가 작을수록 비슷함. `query_uris`로 이미지로 이미지 검색도 됨
- 비전 모델 입력: user 메시지에 텍스트 블록 + `{"type": "image_url", "image_url": {"url": "data:<MIME>;base64,..."}}`
    - 이미지는 바이너리라 base64 글자로 바꿔 data URL로 넣음
- 흐름: 한국어 질문 → 영어 번역 → CLIP 검색(2장) → 비전 모델에 질문 + 이미지 → 한국어 번역. 질문 하나에 Gemini 3번 호출

### Streamlit으로 화면 만들기

- 버튼, 입력이 바뀔 때마다 파일 전체를 맨 위부터 다시 실행함(rerun)
- `st.session_state`: rerun돼도 남는 값. 사용자마다 따로 있음
- `@st.cache_resource`: CLIP 모델, DB 연결처럼 무거운 것을 한 번만 만들어 모든 사용자가 같이 씀
- `st.form`: 입력을 모아 제출 버튼을 누를 때 한 번만 실행. API 호출을 줄임
- 주방(`fashion_rag_core.py`)과 홀(`app.py`)을 나눔
    - 화면 없이 노트북에서 주방 함수만 시험할 수 있고, 화면을 Gradio, FastAPI로 바꿔도 주방은 그대로 씀
- Gradio(Day1_5)는 `gr.Blocks`로 화면을 짜고, `inputs=[...]` 순서가 함수 매개변수 순서와 같아야 함

## 생각해 본 것

**1. (/fashion_rag) 노트북에서 `!pip`과 `%pip`은 무엇이 다른가?**

`!pip`은 다른 파이썬에 깔릴 수 있어서 `%pip`을 쓰는 게 안전함. `%pip`은 지금 커널의 파이썬에 설치함.
설치하고 Restart Kernel이 뜨면 커널을 재시작하고, 그다음엔 설치 셀은 안 돌려도 됨.

**2. (/fashion_rag) 노트북에서 경로 기준은 어떻게 잡나?**

노트북엔 `__file__`이 없어서 `BASE_DIR`은 `os.getcwd()`로 현재 폴더 기준으로 잡음. 경로, 모델명, 개수는 [3] 설정 셀에 몰아 두고 거기만 고치면 됨.
`endswith`에 튜플(`IMAGE_EXTS`)을 넣으면 확장자 여러 개를 한 번에 검사할 수 있음.

**3. (/fashion_rag) 썸네일을 한 캔버스에 붙이려면?**

`thumbnail()`은 비율을 유지하면서 줄여 주고, `convert("RGB")`로 흑백, 투명 이미지를 통일해야 한 캔버스에 붙일 수 있음.
`guess_mime`은 .png면 image/png, 나머지는 image/jpeg로 data URL 형식을 맞춰 줌. 원본은 PNG인데도 jpeg로 고정돼 있었음.

**4. (/fashion_rag) `load_dataset(..., streaming=True)`를 쓰면 무엇이 좋아지나?**

데이터셋 전체(약 3.5GB)를 안 받고 필요한 만큼만 순서대로 읽어 옴. 대신 `ds[0]` 같은 인덱스는 못 쓰고 for문이나 `take(n)`으로 꺼냄.
JPEG는 투명도(RGBA)를 못 담아서 저장 전에 `convert("RGB")`로 바꿈. quality 기본값은 75라 90으로 올려 둠.
[6]은 폴더에 이미 NUM_IMAGES장 이상 있으면 다운로드를 건너뛰어서 여러 번 실행해도 다시 안 받음.

**5. (/fashion_rag) 벡터 DB를 여러 번 만들어도 괜찮나?**

`PersistentClient`는 DB를 디스크(`img_vdb`)에 저장해서 노트북을 다시 켜도 남음. `Client()`는 메모리 전용이라 끄면 사라짐.
`add_images_to_db`는 DB에 있는 id를 먼저 조회하고 없는 것만 추가해서 [9]를 여러 번 실행해도 중복 등록이 안 됨.
query 결과는 [검색어][순위] 2차원 리스트라 `[0]`으로 첫 검색어 결과를 꺼냄.

**6. (/fashion_rag) 번역 체인은 어떻게 만들었나?**

번역 체인은 한 번만 만들고 `target_lang`을 변수로 받아서 영어, 한국어 번역에 같이 씀.
`temperature=0.0`이면 같은 입력에 거의 같은 답이 나와서 번역처럼 정답에 가까운 출력에 맞음.

**7. (/fashion_rag) `ask_fashion_rag` 한 번에 무엇이 일어나나?**

번역 → 검색 → 입력 dict 만들기 → 비전 모델 → 번역 순서로 R, A, G를 한 함수에서 다 돌림. 질문 하나에 Gemini 호출 3번(번역 2번, 비전 1번).

**8. (/fashion_rag) 검색 개수를 4장으로 늘리면? (추가과제 실습 1)**

"a black leather jacket" 4장은 image_0099(0.6913), 0428, 0217, 0245(0.7117). 텍스트로 찾으면 거리가 0.7 근처에 몰려 있음.

**9. (/fashion_rag) 이미지로 이미지를 검색하면 1위는 무엇이고 distance는 얼마인가? (추가과제 실습 2)**

첫 이미지로 찾으니 1위가 image_0001 자기 자신, distance 0.0000. 같은 이미지는 벡터가 똑같아서 거리가 0.
2위 0292는 0.2516으로 텍스트로 찾을 때(0.7대)보다 훨씬 가까움. 이미지끼리가 글과 이미지보다 더 가깝게 놓임.

**10. (/fashion_rag) 가성비 스타일리스트 페르소나는 어떻게 만드나? (추가과제 실습 3)**

system 메시지만 "저렴한 아이템으로 비슷한 느낌을 내는 스타일리스트"로 바꾸고 `budget_prompt | ChatOpenAI(model=VISION_MODEL, base_url=GEMINI_BASE_URL, api_key=GEMINI_API_KEY) | StrOutputParser()`로 체인을 만듦.
"출근룩으로 입을 니트"로 돌리니 image_0358(어두운 카디건 + 패턴 셔츠), 0360(흰 니트 + 퍼 카라 코트)을 짚으면서 유니클로, H&M 같은 싼 대체 아이템과 프렌치 턱, 보풀 제거기 같은 팁을 줌.
페르소나는 system 메시지만 바꾸면 되고 체인 구조(prompt | model | parser)는 그대로임.

**11. (/fashion_rag) 거리 기준값 1.5는 적당한가? (추가과제 실습 4)**

"a person wearing sunglasses" 5개 거리가 0.729~0.747이라 `max_distance=1.5`면 전부 남음. 0.73으로 줄이면 0416, 0386 2개만 남음.
기준값은 실제 거리 분포를 보고 정해야 함.

**12. (/fashion_rag) 확인 퀴즈 1~7**

- CLIP으로 텍스트로 이미지를 찾을 수 있는 이유: 이미지와 설명 글을 같은 벡터 공간에 놓이게 학습해서 글 벡터와 가까운 이미지 벡터를 찾으면 됨.
- distance가 작다: 검색어와 이미지가 더 비슷하다.
- base64로 보내는 이유: 이미지는 바이너리라 JSON 텍스트에 그대로 못 넣음. base64 글자로 바꿔 data URL로 넣으면 파일을 인터넷에 안 올려도 됨.
- streaming=True: 4번 참고.
- `__file__` 에러: `.py` 파일을 실행할 때만 생기는 변수라 노트북에는 없어서 NameError.
- 번역을 두 번 하는 이유: CLIP이 영어 위주라 질문은 영어로 바꿔 검색하고, 영어 답은 사용자에게 보여 주려고 다시 한국어로 바꿈.
- LCEL 단계별 출력: prompt → ChatPromptValue, model → AIMessage, StrOutputParser → str.

**13. (/streamlit_assistant) Streamlit에서 버튼을 누르면 파일은 어떻게 실행되나? 값은 어떻게 남기나?**

파일 전체를 맨 위 1줄부터 다시 실행함(rerun). 다시 실행돼도 값을 남기려면 `st.session_state`. 값이 남고 손님마다 따로 있음.

**14. (/streamlit_assistant) `@st.cache_resource`와 `st.form`은 왜 쓰나?**

`cache_resource`: CLIP 모델, DB 연결처럼 무거운 걸 한 번만 만들고 모든 손님이 꺼내 씀. 안 쓰면 질문마다 600MB CLIP을 다시 불러와서 느림.
`form`: 입력 칸을 바꿔도(Enter, 칸 벗어남) 실행 안 되고 제출 버튼을 누를 때 모아서 한 번만 실행됨. AI 사용료가 절약됨.

**15. (/streamlit_assistant) 처음 만든 앱은 왜 첫 실행에서 멈췄나?**

첫 실행 때 CLIP 가중치를 받고 사진 500장을 전부 CLIP으로 등록하느라 오래 걸림.
`index_images`는 `include=[]`로 id만 받아서 창고에 없는 사진만 50장씩 등록함.

**16. (/streamlit_assistant) Streamlit 앱 코드는 왜 꼭 .py 파일이어야 하나? 주방과 홀을 나누면 좋은 점은?**

`streamlit run 파일.py`로 따로 여는 웹 서버라서 .py 파일이 있어야 함. 노트북에선 `%%writefile`로 저장함.
주방(`fashion_rag_core.py`)과 홀(`app.py`)을 나누면 화면 없이 노트북에서 주방 함수만 바로 실행해 볼 수 있고, 화면을 Gradio, FastAPI로 바꿔도 주방 코드는 그대로 씀.

**17. (/multimodal_rag) 이미지를 왜 굳이 텍스트로 요약하나? (02 생각해 볼 질문 1)**

질문은 글자로 들어오니까 이미지도 글자로 바꿔놔야 같은 텍스트 임베딩으로 비교가 됨. 이미지 그대로면 질문이랑 맞춰볼 방법이 없음.

**18. (/multimodal_rag) 검색은 요약으로 하는데 답은 왜 원본으로 만드나? (02 질문 2, 03 질문 1·2)**

요약은 찾는 용도지 답하는 용도가 X. 요약만 넘기면 표 숫자나 그림 디테일이 빠져서 LLM이 두루뭉술하게 답함. 특히 이미지는 원본 base64를 넘겨야 모델이 그림을 직접 봄.
요약과 원본에 같은 `doc_id`를 안 붙이면 요약으로 찾아도 원본을 꺼낼 연결고리가 없어서 빈 결과나 엉뚱한 원본이 나옴. 청구기호 없는 색인 카드라 책을 못 찾는 거랑 같음.

**19. (/multimodal_rag) `max_concurrency`를 100으로 올리면? (02 질문 3)**

요청이 한꺼번에 몰려서 RateLimitError(429). 빨라지는 게 아니라 실패하고 재시도하느라 느려지고, 반복 실행으로 비용만 나감. 5 정도가 적당.

**20. (/multimodal_rag) InMemoryStore는 커널을 끄면 사라지는데 서비스로 만들려면? (03 질문 3)**

docstore를 디스크나 DB에 남는 걸로 바꿔야 함 (LocalFileStore, Redis 같은 것). 벡터 DB도 Chroma에 `persist_directory`를 줘서 파일로 저장해야 함.
안 그러면 커널 켤 때마다 색인을 처음부터 다시 만들고 임베딩 비용도 또 나감.

## 실행 방법

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# langchain_web_chatbot
cd labs_y1oo5b\langchain_web_chatbot
pip install -r requirements.txt
# .env에 OPENAI_API_KEY=... 를 넣고, VS Code에서 .py를 열어 "Run Cell"로 셀마다 실행

# multimodal_rag (Poppler, Tesseract를 OS에 따로 설치하고 PATH에 넣어야 hi_res 추출이 됨)
cd labs_y1oo5b\multimodal_rag
pip install -r requirements.txt
copy .env.example .env                          # OPENAI_API_KEY 채우기
# data\에 PDF를 넣고 01 → 02 → 03 순서로 셀 실행 (앞 노트북이 data\processed\*.pkl을 남김)
# 02의 LLaVA 이미지 요약 셀은 선택. Ollama 실행 + ollama pull llava:7b 필요 (localhost:11434)

# fashion_rag (Python 3.11)
cd labs_y1oo5b\fashion_rag
pip install -r requirements.txt
copy .env.example .env                          # GEMINI_API_KEY 채우기 (Google AI Studio 무료 발급)
python prepare_data.py                          # 사진 30장만 받기 (수업 노트북은 [6] 셀이 500장 받음)

# streamlit_assistant (fashion_rag와 같은 환경 + streamlit)
cd labs_y1oo5b\streamlit_assistant
pip install streamlit
streamlit run app_practice.py                   # OpenAI 없이 CLIP 검색만
streamlit run app.py                            # http://localhost:8501 (.env에 OPENAI_API_KEY 필요)

# rag_parser
cd labs_y1oo5b\rag_parser
pip install -r requirements.txt
python check_pdf_type.py
python step1_parse.py
```

- 올리지 않은 데이터. 다시 만들거나 받아야 함.
    - `fashion_dataset/`(사진 500장, 51MB), `img_vdb/`(Chroma 벡터 DB): 수업 노트북 [6], [9] 셀이나 앱 첫 실행 때 Hugging Face Fashionpedia에서 받아 만듦.
    - `소득세법_실습데이터.pdf`, 사내규정 문서, rag_parser `data/`: 수업 때 받은 자료라 올리지 않음.
    - multimodal_rag `data/`: 01은 LayoutParser 논문 PDF(`layout-parser-paper.pdf`, arXiv 2103.15348), 모닝학습 시험은 직접 고른 PDF(`invest.pdf`)를 씀. PDF, 추출 그림(`figures/`), 중간 결과(`processed/*.pkl`)는 올리지 않음.
    - 노트북 출력 그림(rate_table.png, hello_langgraph.png 등)과 Streamlit 설명 그림: 출력과 함께 뺌.
- 노트북 첫 셀의 `# %pip install ...`은 원래 매직 명령이라 주석으로 바꿔 둠. 필요하면 앞의 `# `를 지우고 실행.
    - langchain_web_chatbot의 requirements.txt(강사 원본)에는 gradio, langgraph, pydantic 등이 없어서 각 파일 첫 셀의 설치 줄로 더 깔아야 함.

## 헷갈렸던 개념

- **큰 데이터를 GitHub에 안 올리는 이유**
    - git은 커밋한 파일을 지워도 모든 버전을 기록에 남김.
        - 다시 만들 수 있는 데이터(벡터 DB, 받은 데이터셋)는 `.gitignore`로 빼고 README에 받는 법만 적음.
- 이 단원(10~11월) 때 물어본 개념은 개념 기록(`y1oo5b_vulnerable.md`)을 시작하기 전이라 남아 있지 않음.
