# %% [markdown]
# # 페르소나 챗봇 통합본
#
# 페르소나 응답, 명령어, 로그와 대화 메모리를 구현했습니다.
# 같은 기능을 터미널 입력창과 Gradio 웹 UI 두 가지 방식으로 사용할 수 있습니다.
#
# 아래 셀을 순서대로 실행하세요. 구현 출처는 각 코드의 주석에 표시했습니다.
# D1-5 도전과제에서 가져오거나 수정한 부분은 `D1-5 도전과제` 주석으로 구분했습니다.

# %% [markdown]
# ### 실행 환경과 API 키

# %%
import os

try:
    import google.colab
    IS_COLAB = True
    print("✅ Google Colab")
except ImportError:
    IS_COLAB = False
    print("✅ 로컬 Jupyter")

if IS_COLAB:
    from google.colab import userdata

    api_key = userdata.get("OPENAI_API_KEY")
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
else:
    from dotenv import load_dotenv

    load_dotenv()

if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY가 없습니다. Colab 비밀 정보 또는 로컬 .env에 설정하세요.")

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from uuid import uuid4
from datetime import datetime
# 참고: D1-5 도전과제 1 — 웹 UI용 Gradio (설치: pip install gradio)
import gradio as gr

print("✅ API 키 및 패키지 준비 완료")

# %% [markdown]
# ### 모델과 프롬프트

# %%
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

# 참고: D1-4 도전과제 1 — 페르소나와 이전 대화 기록을 프롬프트에 전달
prompt = ChatPromptTemplate.from_messages([
    ("system", "{persona}"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])

print("✅ 모델과 프롬프트 준비 완료")

# %% [markdown]
# ### 페르소나 사전
#
# 각 페르소나에 역할, temperature, 목록 표시용 소개를 저장합니다.

# %%
PERSONAS = {
    # 참고: D1-3 2-2 — 이름을 키로 페르소나 설정 저장
    "분석가": {
        "role": "당신은 10년 차 데이터 분석가입니다. 수치와 근거를 들어 간결하게 답변하세요.",
        "temperature": 0.0,
        "description": "수치와 근거 기반 답변",
    },
    "마케터": {
        "role": "당신은 디지털 마케팅 전문가입니다. 비즈니스 관점과 사례를 들어 답변하세요.",
        "temperature": 0.6,
        "description": "비즈니스 관점과 사례 중심 답변",
    },
    "개발자": {
        "role": "당신은 시니어 백엔드 개발자입니다. 코드 예시와 함께 실용적으로 답변하세요.",
        "temperature": 0.2,
        "description": "코드 예시를 곁들인 실용적 답변",
    },
    "기획자": {
        "role": "당신은 IT 서비스 기획자입니다. 사용자 가치와 우선순위 관점에서 답변하세요.",
        "temperature": 0.4,
        "description": "사용자 가치와 우선순위 중심 답변",
    },
    "디자이너": {
        "role": "당신은 UX 디자이너입니다. 사용자 경험과 시각적 비유로 쉽게 답변하세요.",
        "temperature": 0.8,
        "description": "사용자 경험과 시각적 비유로 쉽게 설명",
    },
}

print(f"✅ {len(PERSONAS)}개 페르소나 등록 완료: {', '.join(PERSONAS)}")

# %% [markdown]
# ### 답변과 명령어

# %%
# 참고: D1-4 도전과제 1 — session_id별 대화 기록 보관
store = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


# 참고: D1-3 3-1~3-2 — 페르소나별 답변 함수
def ask(persona_name: str, question: str, session_id: str) -> str:
    persona = PERSONAS[persona_name]
    # 참고: D1-3 과제 2 — 페르소나별 temperature 적용
    chain = prompt | llm.bind(**{"temperature": persona["temperature"]})
    # 참고: D1-4 도전과제 1 — 체인에 대화 메모리 연결
    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="history",
    )
    result = chain_with_history.invoke(
        {"persona": persona["role"], "question": question},
        config={"configurable": {"session_id": session_id}},
    )
    return result.content


# 참고: D1-3 4-2 — 명령어 처리 함수
def handle_command(user_input: str, current_persona: str) -> tuple[str, bool]:
    parts = user_input.split(maxsplit=1)
    command = parts[0]

    if command in ("/quit", "/exit"):
        print("👋 종료합니다.")
        return current_persona, True

    if command == "/persona":
        print(f"🎭 현재 페르소나: {current_persona}")
    # 참고: D1-3 과제 4 — 페르소나 목록 출력
    elif command == "/list":
        print("🎭 사용 가능한 페르소나:")
        for name, persona in PERSONAS.items():
            print(f"- {name}: {persona['description']}")
    elif command == "/help":
        print("📖 명령어: /quit, /exit, /change <이름>, /persona, /list, /help")
    elif command == "/change":
        new_name = parts[1] if len(parts) > 1 else ""
        if new_name in PERSONAS:
            print(f"✅ 페르소나가 '{new_name}'(으)로 변경되었습니다.")
            return new_name, False
        print(f"❌ '{new_name}'은 등록된 페르소나가 아닙니다.")
        print(f"   사용 가능: {', '.join(PERSONAS)}")
    else:
        print(f"❓ 알 수 없는 명령어: {command} (/help 입력)")

    return current_persona, False

# %% [markdown]
# ### 대화 실행과 로그 저장
#
# 종료하면 질문과 답변을 `chat_log.txt`에 저장합니다.

# %%
# 참고: D1-3 과제 1 — 대화 로그 저장
# 참고: D1-5 도전과제 1 — 터미널과 웹 UI가 같이 쓰도록 로그 항목 생성과 저장을 함수로 분리
def make_log_entry(persona_name: str, question: str, answer: str) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"[{timestamp}] [{persona_name}] 질문: {question}\n답변: {answer}"


def write_log(log: list[str]) -> None:
    with open("chat_log.txt", "w", encoding="utf-8") as log_file:
        log_file.write("\n\n".join(log))


def run_chatbot(initial_persona: str = "분석가") -> None:
    if initial_persona not in PERSONAS:
        raise ValueError(f"등록되지 않은 페르소나입니다: {initial_persona}")

    persona = initial_persona
    # 참고: D1-4 도전과제 1 — 실행별 세션 ID로 대화 분리
    session_id = str(uuid4())
    log = []
    print(f"👋 페르소나 챗봇입니다. (현재: {persona})")
    print("   /help 로 명령어 보기, /quit 로 종료\n")

    while True:
        user_input = input("질문> ").strip()
        if not user_input:
            continue

        if user_input.startswith("/"):
            persona, should_quit = handle_command(user_input, persona)
            if should_quit:
                break
            continue

        answer = ask(persona, user_input, session_id)
        print(f"[{persona}] {answer}\n")
        log.append(make_log_entry(persona, user_input, answer))

    if log:
        write_log(log)
        print("📝 대화 로그를 chat_log.txt에 저장했습니다.")

# %% [markdown]
# ### 챗봇 시작 (터미널)
#
# `/list`로 페르소나를 확인하고 `/change 개발자`처럼 변경하세요.
# `/quit`로 종료해야 다음 셀을 실행할 수 있습니다. 웹 UI만 쓰려면 이 셀을 건너뛰세요.

# %%
run_chatbot()

# %% [markdown]
# ### 웹 UI 함수 (Gradio)
#
# D1-5 도전과제의 Gradio 웹 UI를 합쳤습니다. 메모리와 페르소나별 temperature는 위의 `ask()`를 그대로 사용합니다.
#
# 대화 초기화는 D1-5 도전과제 2에서 비교한 세 전략 가운데 **C(화면과 메모리를 함께 비움)**를 적용했습니다.
#
# | 전략 | 화면 | 메모리 | 결과 |
# |---|:---:|:---:|---|
# | A | 비움 | 유지 | 화면은 비었는데 챗봇이 지운 대화를 기억함 |
# | B | 유지 | 비움 | 화면에 대화가 남아 있는데 챗봇은 기억하지 못함 |
# | C ✅ | 비움 | 비움 | 사용자가 보는 것과 챗봇이 아는 것이 일치함 |

# %%
# 참고: D1-5 도전과제 1 — Gradio에서 호출되는 답변 함수
# D1-5 원본의 full_chain 대신 ask()를 호출해 메모리·temperature 로직을 터미널 버전과 공유
def respond(message: str, history: list, persona_name: str, session_id: str, log: list[str]):
    message = message.strip()
    if not message:
        return "", history, log

    answer = ask(persona_name, message, session_id)

    # 참고: D1-5 도전과제 1 — gr.Chatbot의 messages 형식으로 화면 기록 추가
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    log = log + [make_log_entry(persona_name, message, answer)]
    return "", history, log  # 첫 반환값은 입력창 비우기 용도


# 참고: D1-5 도전과제 2 — 전략 C: 화면과 메모리를 함께 비움
def reset_chat(session_id: str):
    if session_id in store:
        store[session_id].clear()
    return [], "🗑 대화를 초기화했습니다."


# 참고: D1-3 과제 1 + D1-5 도전과제 1 — 웹 UI에서도 로그 저장 (터미널은 종료 시, 웹은 버튼으로 저장)
def save_log(log: list[str]) -> str:
    if not log:
        return "저장할 대화가 없습니다."
    write_log(log)
    return f"📝 대화 {len(log)}개를 chat_log.txt에 저장했습니다."


print("✅ 웹 UI 함수 준비 완료")

# %% [markdown]
# ### 챗봇 시작 (웹 UI)
#
# 드롭다운으로 페르소나를 바꿔도 대화 기억은 이어집니다. 브라우저 탭마다 세션 ID가 따로 만들어져 대화가 섞이지 않습니다.
#
# 확인 순서:
# 1. "내 이름은 진환이야" 입력 → "내 이름이 뭐였지?" 질문 → 이름을 기억하는지 확인
# 2. 페르소나를 바꾸고 같은 질문 → 기억은 유지되고 말투만 달라지는지 확인
# 3. 🗑 대화 초기화 → 같은 질문 → 화면도 비고 이름도 기억하지 못하면 정상

# %%
# 참고: D1-5 도전과제 1 — 페르소나 드롭다운 + 대화창 + 메모리를 Blocks로 구성
gr.close_all()  # 이전에 띄운 Gradio 서버 정리 (포트 충돌 방지)

with gr.Blocks() as demo:
    gr.Markdown("# 🎭 페르소나 챗봇 (메모리 포함)")

    # 참고: D1-4 도전과제 1 — 브라우저 탭(세션)마다 별도 session_id로 대화 분리
    session_state = gr.State()
    log_state = gr.State([])

    # 참고: D1-3 과제 4 — 목록용 소개(description)를 드롭다운 라벨로 표시
    persona_dd = gr.Dropdown(
        choices=[(f"{name} — {p['description']}", name) for name, p in PERSONAS.items()],
        value="분석가",
        label="페르소나",
    )

    # Gradio 6부터 type="messages" 인자가 없어지고 messages 형식이 기본값
    chatbot = gr.Chatbot(label="대화창", height=400)
    msg_box = gr.Textbox(label="메시지", placeholder="입력 후 엔터")

    with gr.Row():
        send_btn = gr.Button("전송", variant="primary")
        # 참고: D1-5 도전과제 2 — 대화 초기화 버튼 (전략 C)
        reset_btn = gr.Button("🗑 대화 초기화", variant="stop")
        save_btn = gr.Button("📝 로그 저장", variant="secondary")

    status = gr.Markdown()

    demo.load(lambda: str(uuid4()), inputs=None, outputs=session_state)

    # 참고: D1-5 도전과제 1 — 클릭과 엔터 모두 같은 함수로 연결
    chat_inputs = [msg_box, chatbot, persona_dd, session_state, log_state]
    chat_outputs = [msg_box, chatbot, log_state]
    send_btn.click(respond, chat_inputs, chat_outputs)
    msg_box.submit(respond, chat_inputs, chat_outputs)

    reset_btn.click(reset_chat, inputs=session_state, outputs=[chatbot, status])
    save_btn.click(save_log, inputs=log_state, outputs=status)

demo.launch()
