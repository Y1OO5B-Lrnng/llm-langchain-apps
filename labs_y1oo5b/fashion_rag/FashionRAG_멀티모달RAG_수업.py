# %%
# LangChain 멀티모달 RAG 실습 — FashionRAG
# CLIP 이미지 검색 + Gemini 비전 모델로 만드는 패션 스타일링 어시스턴트

# %% [markdown]
# - 준비물과 결과물
#
#   | 항목 | 내용 |
#   |---|---|
#   | 준비물 | Gemini API 키 (Google AI Studio 무료 발급), 디스크 여유 약 3GB, 인터넷 연결 |
#   | 결과물 | 한국어로 질문하면 비슷한 패션 사진을 찾아 보여주고 스타일링 조언을 해주는 챗봇 |

# %%
# 사용법
    # 위에서부터 셀을 하나씩 Shift + Enter로 실행하세요. 코드의 주석(#)을 꼭 읽으면서 진행하세요.
    # 실습 셀의 TODO 부분은 직접 채워 넣는 문제입니다.
#
# 학습 목표
    # 1. 멀티모달 RAG의 구조(Retrieval → Augmentation → Generation)를 설명할 수 있다.
    # 2. CLIP이 텍스트와 이미지를 같은 벡터 공간에 놓는 원리를 이해하고, 텍스트로 이미지를 검색할 수 있다.
    # 3. Chroma 벡터 DB에 이미지를 저장(add)하고 검색(query)할 수 있다.
    # 4. LangChain LCEL(프롬프트 | 모델 | 파서)로 번역 체인과 비전 체인을 만들 수 있다.
    # 5. 이미지를 base64 data URL로 변환해 Gemini 비전 모델에 전달할 수 있다.

# %% [markdown]
# - 목차
#
#   | 파트 | 내용 | 셀 |
#   |---|---|---|
#   | 0 | 전체 그림: 멀티모달 RAG 란? | 개념 |
#   | 1 | 환경 준비 (설치·임포트·API 키·설정값) | [환경]~[4] |
#   | 2 | 데이터 준비: Fashionpedia 스트리밍 | [5]~[7] |
#   | 3 | 임베딩 & 벡터 DB: CLIP + Chroma | [8]~[11] |
#   | 4 | LangChain 체인: 번역 체인 / 비전 체인 | [12]~[13] |
#   | 5 | 전체 파이프라인 & 대화형 모드 | [14]~[16] |
#   | 6 | 실습 문제 · 퀴즈 · 정리 | 실습 1~4 |

# %%
# Part 0. 전체 그림: 멀티모달 RAG
# RAG(Retrieval-Augmented Generation) 복습
    # LLM 은 학습하지 않은 정보(우리 회사 상품, 최신 데이터 등)를 모릅니다. 그래서 질문과 관련된 자료를 먼저 찾아서(Retrieval), 프롬프트에 붙여 넣고(Augmentation), 그 자료를 근거로 답하게(Generation) 하는 방식이 RAG 입니다.
#
# 멀티모달(Multimodal) RAG
    # '모달리티(modality)'는 데이터의 종류(텍스트, 이미지, 음성 …)를 뜻합니다.
    # 일반 RAG 가 텍스트 문서를 검색한다면, 멀티모달 RAG 는 이미지를 검색하고 이미지를 볼 수 있는 LLM(비전 모델)에게 전달합니다.
#
# 오늘 만들 FashionRAG 의 흐름
    #  사용자(한국어)  "가을 트렌치코트 스타일링 알려줘"
    #         │
    #         ▼  ① 번역 체인 (gemini-3.5-flash-lite) ← LangChain LCEL
    #  "Trench coat styling for autumn"
    #         │
    #         ▼  ② CLIP 텍스트 임베딩 → Chroma 유사도 검색   ← Retrieval
    #  [image_0123.jpg, image_0456.jpg]   (가장 비슷한 사진 2장)
    #         │
    #         ▼  ③ 이미지 → base64 data URL, 질문과 함께 프롬프트 구성  ← Augmentation
    #         │
    #         ▼  ④ 비전 체인 (gemini-3.5-flash, 이미지 이해)            ← Generation
    #  "In the first image, the beige trench coat ..."
    #         │
    #         ▼  ⑤ 번역 체인
    #  사용자에게 한국어 답변 + 검색된 사진 출력
#
# 사전 준비 단계 (최초 1회)
    #  Fashionpedia 데이터셋 ──(500장 저장)──▶ fashion_dataset/ 폴더
    #                                           │  CLIP 이미지 임베딩
    #                                           ▼
    #                                    Chroma 벡터 DB (img_vdb/)

# %%
# Part 1. 환경 준비
# [환경 준비] 필수 패키지 설치  (최초 1회만 실행)
# %pip  : '지금 이 노트북 커널'의 파이썬 환경에 패키지를 설치하는 매직 명령어 (!pip 는 다른 파이썬 환경에 설치될 수 있으므로 %pip 를 권장)
# -q    : 설치 로그를 간단히(quiet) 출력
#
# 패키지별 역할
    # chromadb         : 벡터 데이터베이스 (이미지 임베딩 저장/검색)
    # open-clip-torch  : CLIP 모델 (텍스트·이미지를 같은 벡터 공간으로 임베딩) -> PyTorch(torch)가 함께 설치되어 수 분 걸릴 수 있음
    # pillow           : 이미지 열기/저장 (PIL)
    # datasets         : Hugging Face 데이터셋 다운로드
    # langchain-core   : 프롬프트 템플릿, 출력 파서, LCEL 체인(|) 등 핵심 기능
    # langchain-openai : LangChain 에서 OpenAI 방식 채팅 모델(ChatOpenAI) 사용. Gemini도 OpenAI 호환 주소가 있어서 이 래퍼로 부름
    # python-dotenv    : .env 파일의 환경변수(API 키) 로드
    # ipywidgets       : 노트북에서 진행 막대(tqdm) 표시
#
# 설치 후 "Restart Kernel"이 필요하다는 메시지가 나오면 커널을 재시작한 뒤 이 셀은 건너뛰고 다음 셀부터 실행하세요.
# %pip -q install "chromadb==1.5.9" open-clip-torch pillow datasets langchain-openai langchain-core python-dotenv
# %pip install -q ipywidgets

# %% [markdown]
# - 핵심 라이브러리 한눈에 보기
#
#   | 라이브러리 | 역할 | 오늘 사용하는 기능 |
#   |---|---|---|
#   | **datasets** | Hugging Face 데이터셋 로드 | `load_dataset(..., streaming=True)` |
#   | **open_clip / torch** | CLIP 모델 실행 | Chroma 의 `OpenCLIPEmbeddingFunction` 내부에서 사용 |
#   | **chromadb** | 벡터 DB | `PersistentClient`, `add`, `query` |
#   | **langchain-core** | LLM 앱 구성요소 | `ChatPromptTemplate`, `StrOutputParser`, `\|` |
#   | **langchain-openai** | OpenAI 호환 API 연결 (여기서는 Gemini) | `ChatOpenAI` |

# %%
# [1] 라이브러리 임포트

# 파이썬 표준 라이브러리
import os                    # 파일/폴더 경로 조작, 환경변수 읽기·쓰기
import base64                # 이미지(바이너리) -> 텍스트(base64 문자열) 변환
from getpass import getpass  # API 키를 화면에 노출하지 않고 입력받기

# 환경변수
from dotenv import load_dotenv   # .env 파일 내용을 os.environ 으로 불러옴

# 벡터 데이터베이스 (Chroma)
import chromadb
from chromadb.utils.embedding_functions import OpenCLIPEmbeddingFunction  # 텍스트/이미지를 CLIP 벡터로 바꿔주는 '임베딩 함수'
from chromadb.utils.data_loaders import ImageLoader  # DB에 저장된 이미지 경로(URI)를 실제 이미지 배열로 읽어오는 '데이터 로더'

# 데이터셋
from datasets import load_dataset   # Hugging Face Hub 데이터셋 로더

# LangChain
from langchain_openai import ChatOpenAI                    # OpenAI 호환 채팅 모델 래퍼 (Gemini 호출에 씀)
from langchain_core.prompts import ChatPromptTemplate      # 대화형 프롬프트 템플릿
from langchain_core.output_parsers import StrOutputParser  # 모델 응답 -> 순수 문자열

# 이미지 처리 & 노트북 출력
from PIL import Image                          # 이미지 열기/리사이즈/합치기
from IPython.display import display, Markdown  # 노트북에 이미지·마크다운 예쁘게 출력

print("라이브러리 임포트 완료")

# %%
# [2] Gemini API 키 설정

load_dotenv()                                   # .env 파일을 찾아 환경변수로 등록
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")    # 환경변수에서 키 읽기 (없으면 None)

if not GEMINI_API_KEY:
    GEMINI_API_KEY = getpass("Gemini API 키를 입력하세요: ").strip()  # .env 도 환경변수도 없으면 직접 입력받음 (입력 내용은 화면에 표시되지 않음)

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY 가 설정되지 않았습니다. .env 파일 또는 입력으로 설정하세요.")  # 그래도 비어 있으면 더 진행할 수 없으므로 명확한 에러를 발생시킴

print("API 키 설정 완료:", GEMINI_API_KEY[:6] + "...")  # 키 전체를 출력하면 보안상 위험하므로 앞 6자리만 확인용으로 출력

# %%
# [3] 실습 설정값 (한 곳에서 관리)
# 설정값을 한 곳에 모으는 이유: 경로·모델명·개수 같은 값이 코드 곳곳에 흩어져 있으면 바꾸기 어렵습니다. 맨 위 설정 셀만 고치면 전체 동작이 바뀌도록 만드는 것이 좋습니다.

BASE_DIR = os.getcwd()  # 원본 스크립트의 os.path.abspath(__file__) 는 .py 파일에서만 동작합니다. 주피터 노트북에는 __file__ 변수가 없으므로(NameError) 현재 작업 폴더를 기준으로 합니다.

DATASET_FOLDER  = os.path.join(BASE_DIR, "fashion_dataset")  # 이미지를 저장할 폴더
VDB_PATH        = os.path.join(BASE_DIR, "img_vdb")          # Chroma DB 저장 폴더
COLLECTION_NAME = "fashion_images"   # Chroma 컬렉션(=테이블) 이름 (3자 이상, 영문/숫자/._-)

NUM_IMAGES = 500     # 데이터셋에서 가져올 이미지 수 (수업 시간이 부족하면 100 정도로 줄이세요)
N_RESULTS  = 2       # 질문 하나당 검색할 이미지 수 (비전 프롬프트에 이미지 2장이 들어감)

# 사용할 Gemini 모델 (Google AI Studio 무료 등급. 계정에서 사용 가능한 모델로 바꿔도 됩니다)
GEMINI_BASE_URL   = "https://generativelanguage.googleapis.com/v1beta/openai/"  # Gemini 의 OpenAI 호환 주소. ChatOpenAI 가 이 주소로 요청을 보냄
TRANSLATION_MODEL = "gemini-3.5-flash-lite"   # 한<->영 번역용 (가볍고 빠른 모델)
VISION_MODEL      = "gemini-3.5-flash"        # 이미지를 이해하는 비전 모델

IMAGE_EXTS = (".jpg", ".jpeg", ".png")  # 이미지로 인식할 확장자 (원본은 .png 만 처리)

print("작업 폴더   :", BASE_DIR)
print("이미지 폴더 :", DATASET_FOLDER)
print("벡터DB 폴더 :", VDB_PATH)

# %%
# [4] 보조 함수: 이미지 파일 목록 / 썸네일 그리드 출력 / MIME 추정

def list_image_files(folder):
    """folder 안의 이미지 파일 이름을 '정렬된 리스트'로 반환합니다.

    - 폴더가 없으면 빈 리스트를 반환합니다.
    - 파일명을 image_0001.jpg 처럼 0으로 채워(zero-padding) 저장하기 때문에
      문자열 정렬 결과가 곧 숫자 순서와 같아집니다.
    """
    if not os.path.isdir(folder):          # 폴더 자체가 없을 때
        return []
    return sorted(
        f for f in os.listdir(folder)      # 폴더 안의 모든 파일 이름 중
        if f.lower().endswith(IMAGE_EXTS)  # 이미지 확장자로 끝나는 것만 선택
    )


def show_image_grid(paths, captions=None, thumb=220):
    """여러 이미지 경로를 받아 가로로 이어 붙인 '썸네일 한 장'으로 노트북에 출력합니다.
    (matplotlib 없이 PIL 만으로 구현)"""
    thumbs = []
    for p in paths:
        img = Image.open(p).convert("RGB")   # 흑백/투명 이미지도 RGB 로 통일
        img.thumbnail((thumb, thumb))        # 비율을 유지하며 thumb 픽셀 이내로 축소
        thumbs.append(img)
    if not thumbs:
        print("(표시할 이미지가 없습니다)")
        return
    # 가로로 나란히 붙일 빈 캔버스 생성 (흰 배경, 이미지 사이 10px 여백)
    gap = 10
    width = sum(t.width for t in thumbs) + gap * (len(thumbs) - 1)
    height = max(t.height for t in thumbs)
    canvas = Image.new("RGB", (width, height), "white")
    x = 0
    for t in thumbs:
        canvas.paste(t, (x, 0))              # (x, 0) 위치에 썸네일 붙이기
        x += t.width + gap
    display(canvas)                          # 노트북에 이미지 출력
    if captions:
        print(" | ".join(captions))


def guess_mime(path):
    """파일 확장자로 이미지 MIME 타입을 추정합니다. (data URL 만들 때 사용)"""
    ext = os.path.splitext(path)[1].lower()
    return "image/png" if ext == ".png" else "image/jpeg"

print("보조 함수 정의 완료")

# %%
# Part 2. 데이터 준비 — Fashionpedia
# Fashionpedia 데이터셋
    # 일상·셀럽 행사 패션 사진에 27개 의류 카테고리, 19개 의류 부위, 294개 세부 속성을 라벨링한 데이터셋 (CC BY 4.0)
    # Hugging Face ID: detection-datasets/fashionpedia — train 45,623장 / val 1,158장
    # 원래는 객체 탐지(Object Detection)용이지만, 오늘은 사진만 꺼내서 검색 대상으로 사용합니다.

# [5] 데이터셋 불러오기 & 이미지 저장 함수

def setup_dataset():
    """Fashionpedia 데이터셋을 '스트리밍' 모드로 연결합니다.

    """
    dataset = load_dataset("detection-datasets/fashionpedia", split="train", streaming=True)
    # 데이터셋 변수에. load_dataset 함수로 detection-datasets 계정의 fashionpedia 데이터셋을 연결, 분할된 train만 가져옴, streaming 파라미터는 켜둠
    os.makedirs(DATASET_FOLDER, exist_ok=True)
    return dataset


def save_images(dataset, dataset_folder=DATASET_FOLDER, num_images=NUM_IMAGES):
    """스트리밍 데이터셋에서 앞쪽 num_images 장을 JPEG 파일로 저장합니다.

    - dataset.take(n)  : 스트림에서 앞의 n개 샘플만 꺼냄
    - example["image"] : 데이터셋의 'image' 컬럼 -> PIL.Image 객체로 자동 디코딩됨
    - 파일명 image_0001.jpg : 0 패딩으로 정렬 순서 == 번호 순서 보장
      (원본의 image_1.png, image_10.png, image_100.png ... 사전식 정렬 문제 해결)
    - JPEG 저장 : 원본 사진이 JPEG 이므로 PNG 보다 용량이 훨씬 작고,
      이후 Gemini 로 base64 전송할 때 데이터량도 줄어듦
    """
    saved = 0
    for i, example in enumerate(dataset.take(num_images)):
        image = example["image"]
        file_path = os.path.join(dataset_folder, f"image_{i+1:04d}.jpg")  # 0 패딩 4자리

        image.convert("RGB").save(file_path, format="JPEG", quality=90)
        saved += 1

        if saved % 50 == 0:
            print(f" .... {saved} / {num_images}장 저장")
    print(f"{saved}장의 이미지를 '{dataset_folder}'에 저장완료!")
    return saved


print("데이터셋 함수 정의 완료")

# %% [markdown]
# - 스트리밍(streaming) 모드
#
#   | 방식 | 동작 | 500장 쓰려면 |
#   |---|---|---|
#   | 일반 `load_dataset(id)` | 전체 파일을 디스크에 받은 뒤 로드 | **약 3.5GB 전부** 다운로드 |
#   | `load_dataset(id, streaming=True)` | 필요한 만큼만 순서대로 읽어 옴 | 500장 분량만 다운로드 |
#
#   `streaming=True` 이면 결과가 `IterableDataset` 이 되어 인덱스 접근(`ds[0]`) 대신 **반복(for)·`.take(n)`** 으로 사용합니다.

# %%
# [6] 데이터셋 준비 실행 (이미 저장돼 있으면 건너뜀)
# 이미 저장된 이미지 목록
existing_files = list_image_files(DATASET_FOLDER)
if len(existing_files) >= NUM_IMAGES:
    print(f"{len(existing_files)}장 이미지가 이미 '{DATASET_FOLDER}'에 저장돼 있습니다. 건너뜁니다.")
else:
    dataset = setup_dataset()                         # dataset 변수에. setup_dataset 함수로 fashionpedia 스트림 연결, 저장 폴더도 만듦
    save_images(dataset, DATASET_FOLDER, NUM_IMAGES)  # save_images 함수로 dataset 앞쪽 NUM_IMAGES장을 DATASET_FOLDER에 jpg로 저장

image_files = list_image_files(DATASET_FOLDER)  # image_files 변수에. 저장 끝난 폴더를 list_image_files 함수로 다시 읽어 정렬된 파일명 담음
print("저장된 이미지 수:", len(image_files))
print("파일명 예시   :", image_files[:3])

# %%
# [7] 저장된 이미지 미리보기 (데이터가 어떻게 생겼는지 눈으로 확인)
sample_files = image_files[:5]                                          # sample_files 변수에. image_files 앞에서 5개만 자름
sample_paths = [os.path.join(DATASET_FOLDER, f) for f in sample_files]  # sample_paths 변수에. 파일명마다 DATASET_FOLDER 붙여 전체 경로로 바꿈
show_image_grid(sample_paths, captions=sample_files)                   # show_image_grid 함수로 5장을 가로 한 장으로 출력, captions에 파일명

# %%
# Part 3. 임베딩 & 벡터 DB — CLIP + Chroma
# 임베딩(Embedding)이란?
    # 데이터를 의미를 담은 숫자 벡터로 바꾼 것입니다. 의미가 비슷하면 벡터도 가까워집니다.
#
# CLIP (Contrastive Language-Image Pre-training)
    # OpenAI 가 2021년에 발표한 모델 구조이며, 오늘 쓰는 것은 LAION 이 공개 데이터(LAION-2B, 약 20억 쌍)로 학습한 OpenCLIP ViT-B-32입니다.
    # 이미지 인코더와 텍스트 인코더 두 개로 구성되며, 둘 다 512차원 벡터를 출력합니다.
    # 학습 방법(대조 학습): "사진–설명" 짝은 벡터를 가깝게, 짝이 아닌 것은 멀게 만들도록 학습.
    # 결과적으로 텍스트와 이미지가 같은 공간에 놓여, "a red dress" 텍스트 벡터 근처에 빨간 드레스 사진 벡터들이 모입니다.
    #            512차원 공간 (개념도)
    #    "a red dress" ●──┐
    #                     ├─ 가까움 →  빨간 드레스 사진
    #                     └─ 가까움 →  와인색 원피스 사진
    #    "a black jacket" ●────────→  검정 재킷 사진   (빨간 드레스와는 멀다)
#
# 거리(distance) 읽는 법
    # Chroma 기본 거리 함수는 제곱 유클리드 거리(L2²)입니다. 작을수록 비슷합니다.
    # CLIP 벡터는 길이 1로 정규화되어 있어 L2² = 2 − 2 × 코사인유사도 관계가 성립 → 순위는 코사인 유사도와 동일합니다.

# [8] Chroma 벡터 DB 설정 & 이미지 등록 함수

def setup_chroma_db(vdb_path=VDB_PATH, collection_name=COLLECTION_NAME):
    """CLIP 임베딩 함수를 연결한 Chroma 컬렉션을 생성(또는 기존 것 로드)해 반환합니다."""
    chroma_client = chromadb.PersistentClient(path=vdb_path)  # 디스크(vdb_path)에 DB를 저장 -> 노트북을 껐다 켜도 유지 (chromadb.Client() 는 메모리 전용이라 종료 시 사라짐)
    image_loader = ImageLoader()  # add/query 때 넘긴 uris(파일 경로)를 실제 이미지(numpy 배열)로 읽어줌

    # OpenCLIPEmbeddingFunction : 기본값 ViT-B-32 모델 + laion2b_s34b_b79k 가중치
        # 첫 실행 시 Hugging Face 에서 약 600MB 가중치를 다운로드 (이후 캐시 사용)
        # 텍스트와 이미지를 '같은 512차원 공간'의 벡터로 변환 -> 텍스트로 이미지 검색 가능
    clip = OpenCLIPEmbeddingFunction()

    # get_or_create_collection : 같은 이름의 컬렉션이 있으면 가져오고, 없으면 새로 만듦
    image_vdb = chroma_client.get_or_create_collection(
        name=collection_name,
        embedding_function=clip,     # 저장/검색 시 자동으로 벡터를 계산할 함수
        data_loader=image_loader,    # uris -> 이미지 로딩 담당
    )
    return image_vdb


def add_images_to_db(image_vdb, dataset_folder=DATASET_FOLDER, batch_size=50):
    """폴더의 이미지를 벡터 DB에 등록합니다. 이미 등록된 이미지는 건너뜁니다.

    [원본 코드의 문제]
      - id 를 enumerate 번호로 부여 -> 사전식 정렬 때문에 id '1' 이 image_10.png 를 가리킴
      - DB 폴더 존재 여부로만 판단 -> 등록 도중 실패하면 빈 DB 를 계속 재사용
    [수정]
      - id = 파일명(확장자 제외)  예) 'image_0001'  -> id 와 파일이 항상 일치
      - DB에 이미 있는 id 를 조회해서 '없는 것만' 추가 (여러 번 실행해도 안전 = 멱등성)
    """
    files = list_image_files(dataset_folder)
    ids  = [os.path.splitext(f)[0] for f in files]           # 'image_0001.jpg' -> 'image_0001'
    uris = [os.path.join(dataset_folder, f) for f in files]  # 이미지 전체 경로

    existing_ids = set(image_vdb.get(include=[])["ids"])  # include=[] : 벡터·문서 등은 빼고 id 만 가볍게 조회
    new_items = [(i, u) for i, u in zip(ids, uris) if i not in existing_ids]

    if not new_items:
        print(f"추가할 새 이미지가 없습니다. (현재 DB 이미지 수: {image_vdb.count()})")
        return

    print(f"새 이미지 {len(new_items)}장을 임베딩하여 등록합니다. (CPU 기준 수 분 소요)")

    # batch_size 장씩 나눠서 추가 -> 진행 상황 확인 + 메모리 사용량 제한
    for start in range(0, len(new_items), batch_size):
        batch = new_items[start:start + batch_size]
        image_vdb.add(
            ids=[i for i, _ in batch],    # 각 항목의 고유 ID (문자열)
            uris=[u for _, u in batch],   # 이미지 경로 -> ImageLoader 가 읽고 CLIP 이 임베딩
        )
        print(f"  ... {min(start + batch_size, len(new_items))}/{len(new_items)} 등록")
    print(f"이미지가 벡터 데이터베이스에 추가되었습니다. (총 {image_vdb.count()}장)")

print("벡터 DB 함수 정의 완료")

# %% [markdown]
# - 벡터 DB — Chroma
#
#   | 개념 | 설명 | 코드 |
#   |---|---|---|
#   | Client | DB 연결. `PersistentClient` 는 디스크에 저장 | `chromadb.PersistentClient(path=...)` |
#   | Collection | 테이블 같은 단위 | `get_or_create_collection(name=...)` |
#   | Embedding Function | 데이터 → 벡터 자동 변환 | `OpenCLIPEmbeddingFunction()` |
#   | Data Loader | URI(경로) → 실제 데이터 로딩 | `ImageLoader()` |
#   | add / query | 저장 / 유사도 검색 | `add(ids, uris)`, `query(query_texts, n_results)` |
#
#   **`add(uris=...)` 내부 동작**: 경로 → `ImageLoader` 가 이미지 읽기 → CLIP 이미지 인코더 → 벡터 저장
#   **`query(query_texts=...)` 내부 동작**: 텍스트 → CLIP 텍스트 인코더 → 저장된 이미지 벡터들과 거리 계산 → 가까운 순 반환

# %%
# [9] 벡터 DB 생성 및 이미지 등록 실행
image_vdb = setup_chroma_db()                # 컬렉션 생성 또는 로드 (CLIP 모델 로딩 포함)
add_images_to_db(image_vdb, DATASET_FOLDER)  # 아직 없는 이미지만 임베딩하여 저장

print("컬렉션 이름:", image_vdb.name, "/ 저장된 항목 수:", image_vdb.count())

# %%
# [10] 텍스트로 이미지 검색 & 결과 출력 함수

def query_db(image_vdb, query, results=N_RESULTS):
    """텍스트 query 와 가장 가까운 이미지를 results 개 검색합니다.

    - query_texts : 검색어 리스트 (여러 개를 한 번에 검색 가능 -> 결과도 2차원 리스트)
    - n_results   : 검색어당 반환할 결과 수
    - include     : 결과에 포함할 항목 ('ids' 는 항상 포함됨)
        'uris'      -> 이미지 파일 경로
        'distances' -> 거리(작을수록 비슷함)
    """
    return image_vdb.query(
        query_texts=[query],
        n_results=results,
        include=["uris", "distances"],
    )


def print_results(results):
    """query_db 결과를 사람이 읽기 좋게 출력하고 썸네일도 보여줍니다.

    결과 구조 예시 (검색어 1개, 결과 2개):
      {'ids':       [['image_0042', 'image_0310']],
       'uris':      [['.../image_0042.jpg', '.../image_0310.jpg']],
       'distances': [[1.52, 1.55]]}
      -> 바깥 리스트 = 검색어 순서, 안쪽 리스트 = 순위 순서  =>  [0] 으로 첫 검색어 결과 선택
    """
    uris = results["uris"][0]
    for rank, uri in enumerate(uris):
        print(f"[{rank + 1}위] ID: {results['ids'][0][rank]}")
        print(f"      Distance: {results['distances'][0][rank]:.4f}")
        print(f"      Path: {uri}")
    captions = [f"{rank + 1}위 {results['ids'][0][rank]}" for rank in range(len(uris))]
    show_image_grid(uris, captions)

print("검색 함수 정의 완료")

# %%
# [11] 검색 테스트 (LLM 없이 CLIP + Chroma 만으로 동작)
# CLIP 은 주로 영어 데이터로 학습되었으므로 검색어는 '영어'로 넣는 것이 좋습니다.
test_query = "a red dress"
results = query_db(image_vdb, test_query, results=3)
print_results(results)

# 생각해 보기: 검색어를 한국어 "빨간 드레스"로 바꿔 이 셀을 다시 실행해 보세요. 결과가 어떻게 달라지나요? 왜 그럴까요?

# %%
# Part 4. LangChain 체인 — 번역 체인 & 비전 체인
# LCEL (LangChain Expression Language)
    # |(파이프) 연산자로 구성요소를 이어 체인을 만듭니다. 앞 단계의 출력이 다음 단계의 입력이 됩니다.
    #  {"text": "...", "target_lang": "English"}   ← invoke() 에 넣는 dict
    #         │  ChatPromptTemplate  : 변수를 채워 메시지 목록 생성
    #         ▼
    #  [SystemMessage, HumanMessage]
    #         │  ChatOpenAI          : Gemini API 호출
    #         ▼
    #  AIMessage(content="...")
    #         │  StrOutputParser     : content 만 꺼냄
    #         ▼
    #  "..." (str)

# [12] 번역 체인 (LCEL: 프롬프트 | 모델 | 파서)
# 원본은 translate() 를 호출할 때마다 모델·프롬프트·체인을 새로 만들었습니다.
# -> 체인을 '한 번만' 만들고, 목표 언어(target_lang)도 프롬프트 변수로 받아 재사용합니다.

translation_model = ChatOpenAI(model=TRANSLATION_MODEL, base_url=GEMINI_BASE_URL, api_key=GEMINI_API_KEY, temperature=0.0)  # temperature=0.0 : 무작위성 최소화 -> 번역처럼 '정답에 가까운 출력'이 필요할 때 사용

# ChatPromptTemplate.from_messages : (역할, 내용) 튜플 리스트로 대화형 프롬프트 생성
    # {target_lang}, {text} 는 invoke 할 때 채워지는 '자리표시자(변수)'
translation_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a professional translator. "
               "Translate the following text to {target_lang}. "
               "Keep markdown formatting. Output only the translation."),
    ("user", "{text}"),
])

# | (파이프) 연산자로 구성요소를 연결 = LCEL(LangChain Expression Language)
    # 입력 dict -> 프롬프트(메시지 목록) -> 모델(AIMessage) -> 파서(str)
translation_chain = translation_prompt | translation_model | StrOutputParser()


def translate(text, target_lang):
    """text 를 target_lang(예: 'English', 'Korean')으로 번역한 문자열을 반환합니다."""
    return translation_chain.invoke({"text": text, "target_lang": target_lang})


# 동작 확인
print(translate("데이트할 때 입을 빨간 원피스", "English"))

# %% [markdown]
# - LCEL 구성요소
#
#   | 구성요소 | 역할 |
#   |---|---|
#   | `ChatPromptTemplate.from_messages([...])` | `("system", ...)`, `("user", ...)` 역할별 메시지 템플릿. `{변수}` 자리표시자 사용 |
#   | `ChatOpenAI(model, temperature)` | OpenAI 방식 채팅 모델. `base_url`, `api_key`를 주면 Gemini 같은 OpenAI 호환 API도 부름. `temperature` 0 = 일관된 답, 높을수록 다양한 답 |
#   | `StrOutputParser()` | `AIMessage` → 문자열 |
#   | `chain.invoke(dict)` | 체인 실행 |

# %%
# [13] 비전(멀티모달) 체인: 텍스트 + 이미지 2장을 함께 LLM 에 전달
# 비전 모델에 이미지를 보내는 방법
    # 비전 모델(gemini-3.5-flash 등)은 user 메시지에 콘텐츠 블록 리스트를 받습니다.
    # [
    #   {"type": "text",      "text": "질문 ..."},
    #   {"type": "image_url", "image_url": {"url": "https://... 또는 data:image/jpeg;base64,...."}},
    # ]
#
# base64 와 data URL
    # 이미지 파일은 바이너리(0과 1)라서 JSON 텍스트에 바로 넣을 수 없습니다.
    # base64는 바이너리를 A-Z a-z 0-9 + / 64개 문자로 표현하는 인코딩입니다 (용량은 약 1.33배로 늘어남).
    # MIME 타입은 실제 파일 형식과 맞춰야 합니다 (.jpg → image/jpeg, .png → image/png).
    #  image_0123.jpg (bytes) ─b64encode─▶ b'/9j/4AAQSk...' ─decode─▶ '/9j/4AAQSk...' (str)
    #                                                               ─▶ 'data:image/jpeg;base64,/9j/4AAQSk...'

def setup_vision_chain():
    """패션 스타일링 조언을 생성하는 '프롬프트 | 비전모델 | 파서' 체인을 반환합니다."""
    vision_model = ChatOpenAI(model=VISION_MODEL, base_url=GEMINI_BASE_URL, api_key=GEMINI_API_KEY, temperature=0.0)  # Gemini flash 모델은 이미지를 입력으로 이해하는 멀티모달 모델
    parser = StrOutputParser()

    # system: 모델의 역할·말투 지정
        # (해석) 당신은 유용한 패션 및 스타일링 보조자입니다. 제공된 이미지의 특정 부분을 직접 언급하며 이미지 컨텍스트를 사용해 질문에 답하세요. 대화하듯 답하고 목록은 너무 많이 쓰지 마세요. 강조와 구조화를 위해 마크다운을 사용하세요.
    #
    # user: '콘텐츠 블록 리스트' 형식 -> 텍스트 블록 1개 + 이미지 블록 2개
        # 이미지 블록의 url 에 data URL(= data:<MIME>;base64,<데이터>)을 넣으면 이미지 파일을 인터넷에 올리지 않고도 모델에 직접 전달할 수 있음
        # [원본 수정] PNG 파일인데 'image/jpeg' 로 고정 -> 실제 파일 형식(MIME)을 변수로 전달
    image_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful fashion and styling assistant. "
         "Answer the user's question using the given image context with direct references "
         "to parts of the images provided. Maintain a more conversational tone, "
         "don't make too many lists. Use markdown formatting for highlights, emphasis, and structure."),
        ("user", [
            {"type": "text", "text": "What are some ideas for styling {user_query}"},
            {"type": "image_url", "image_url": {"url": "data:{image_mime_1};base64,{image_data_1}"}},
            {"type": "image_url", "image_url": {"url": "data:{image_mime_2};base64,{image_data_2}"}},
        ]),
    ])
    return image_prompt | vision_model | parser  # 프롬프트 -> 모델 -> 문자열 파서 를 하나의 체인으로 연결해 반환


def encode_image(path):
    """이미지 파일을 읽어 base64 문자열로 변환합니다.
    바이너리(bytes) --b64encode--> base64 bytes --decode('utf-8')--> 일반 문자열(str)"""
    # 'rb' = 바이너리 읽기 모드
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def format_prompt_inputs(data, user_query):
    """검색 결과(data)와 질문으로 비전 프롬프트에 넣을 입력 dict 를 만듭니다.

    반환 예시: {'user_query': '...', 'image_data_1': '/9j/4AAQ...', 'image_mime_1': 'image/jpeg', ...}
    """
    uris = data["uris"][0]  # 첫 번째 검색어의 결과 경로 목록

    # 원본 코드는 결과가 2개 미만이면 IndexError 로 중단됨 -> 이해하기 쉬운 메시지로 안내
    if len(uris) < 2:
        raise ValueError(f"이미지가 최소 2장이 필요합니다. 검색결과 {len(uris)}장")

    inputs = {"user_query": user_query}

    # 상위 2장만 사용 (n = 1, 2)
    for n, path in enumerate(uris[:2], start=1):
        inputs[f"image_data_{n}"] = encode_image(path)
        inputs[f"image_mime_{n}"] = guess_mime(path)
    return inputs


vision_chain = setup_vision_chain()
print("비전 체인 준비 완료")

# %%
# Part 5. 전체 파이프라인 조립
# [14] 전체 파이프라인: 한국어 질문 -> 번역 -> 검색 -> 비전 LLM -> 번역 -> 출력

def ask_fashion_rag(query_ko, n_results=N_RESULTS, show=True):
    """한국어 질문 하나를 받아 FashionRAG 전체 과정을 실행하고 결과 dict 를 반환합니다."""
    # ① 한국어 질문 -> 영어 (CLIP 검색 품질과 LLM 이해도를 높이기 위해)
    query_en = translate(query_ko, "English")

    # ② CLIP 임베딩 기반 이미지 검색 (Retrieval)
    results = query_db(image_vdb, query_en, results=n_results)

    # ③ 검색된 이미지 + 질문을 프롬프트 입력으로 변환 (Augmentation)
    prompt_input = format_prompt_inputs(results, query_en)

    # ④ 비전 모델이 이미지를 보고 스타일링 조언 생성 (Generation)
    response_en = vision_chain.invoke(prompt_input)

    # ⑤ 영어 답변 -> 한국어
    response_ko = translate(response_en, "Korean")

    if show:
        print("번역된 검색어:", query_en)
        print("\n[검색된 이미지]")
        print_results(results)
        print("\n[FashionRAG 의 응답]")
        display(Markdown(response_ko))   # 마크다운(굵게, 제목 등)을 렌더링해서 출력

    return {"query_en": query_en, "results": results,
            "response_en": response_en, "response_ko": response_ko}

# %% [markdown]
# - 지금까지 만든 부품을 RAG 순서대로 연결
#
#   | 단계 | 함수 | RAG 역할 |
#   |---|---|---|
#   | ① 질문 번역 | `translate(query_ko, "English")` | 전처리 |
#   | ② 이미지 검색 | `query_db(image_vdb, query_en)` | **R**etrieval |
#   | ③ 프롬프트 입력 구성 | `format_prompt_inputs(results, query_en)` | **A**ugmentation |
#   | ④ 답변 생성 | `vision_chain.invoke(prompt_input)` | **G**eneration |
#   | ⑤ 답변 번역 | `translate(response_en, "Korean")` | 후처리 |

# %%
# [15] FashionRAG 실행해 보기
answer = ask_fashion_rag("결혼식 하객룩으로 어울리는 원피스 스타일링 알려줘")  # 다른 질문으로도 바꿔 실행해 보세요. 예) "하객룩으로 어울리는 원피스", "캐주얼한 데님 재킷 코디", "여름 휴가지에서 입을 린넨 셔츠"

# %%
# [16] (선택) 대화형 모드 - 원본 스크립트의 while 루프
RUN_INTERACTIVE = False  # 노트북에서 input() 무한 루프를 바로 돌리면 '셀 전체 실행' 시 멈춘 것처럼 보이므로 기본값은 False 입니다. 직접 대화해 보고 싶을 때만 True 로 바꿔 실행하세요.

if RUN_INTERACTIVE:
    print("FashionRAG 가 여러분의 서비스를 위해 준비되었습니다!")
    while True:
        query_ko = input("\n스타일 질문을 입력하세요 (종료: quit): ").strip()
        if query_ko.lower() in ("quit", "exit", "q", "종료"):
            print("FashionRAG 를 종료합니다.")
            break
        if not query_ko:          # 빈 입력은 무시
            continue
        try:
            ask_fashion_rag(query_ko)
        except Exception as e:    # API 오류 등이 나도 루프가 죽지 않도록 처리
            print("오류가 발생했습니다:", e)
else:
    print("대화형 모드를 사용하려면 RUN_INTERACTIVE = True 로 바꾸고 다시 실행하세요.")
