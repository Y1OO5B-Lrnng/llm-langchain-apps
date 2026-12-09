# %% [markdown]
# (1104) 데이터 추출 · 분할

# %%
# 0. 환경 검증
import shutil
import sys

print("Python:", sys.version.split()[0])
print("가상환경 경로:", sys.prefix)
print("가상환경 안에서 실행 중?", ".venv" in sys.prefix)
print()

# OS 패키지 확인 (pip로 설치되지 않는 것들)
print("Poppler  :", "OK" if shutil.which("pdftoppm") else "✗ 미설치 — Path 확인 후 재시작")
print("Tesseract:", "OK" if shutil.which("tesseract") else "✗ 미설치 — Path 확인 후 재시작")
print()
for mod in ["langchain", "unstructured", "unstructured_inference", "chromadb", "tiktoken", "PIL"]:
    try:
        __import__(mod)
        print(f"{mod:22s}: OK")
    except ImportError:
        print(f"{mod:22s}: ✗ 미설치")

# %%
# 경로 설정
import os
import time
import pickle
from collections import Counter
from pathlib import Path

from langchain_text_splitters import CharacterTextSplitter
from unstructured.partition.pdf import partition_pdf

# notebooks/ 에서 실행하면 한 단계 위가 프로젝트 루트
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

fname = "layout-parser-paper.pdf"
fpath = str(PROJECT_ROOT / "data") + os.sep          # PDF가 있는 폴더 (끝에 경로 구분자 필요)
figures_dir = PROJECT_ROOT / "data" / "figures"      # 추출 이미지 폴더 (= fpath + "figures")
processed_dir = PROJECT_ROOT / "data" / "processed"  # 중간 결과(pkl) 저장 폴더

print("PDF 경로   :", fpath + fname)
print("PDF 존재   :", os.path.exists(fpath + fname))
print("이미지 폴더:", figures_dir)

# %%
# 4-1. 추출 함수
def extract_pdf_elements(path, fname):
    """
    PDF 파일에서 이미지, 테이블, 텍스트 블록을 추출합니다.

    path : 파일 경로 (추출된 이미지 파일이 저장될 위치)
    fname: 파일 이름
    """
    return partition_pdf(
        filename=path + fname,
        strategy="hi_res",                # 정밀 추출 전략
        extract_images_in_pdf=True,       # 이미지 추출
        infer_table_structure=True,       # 표 구조 추론
        chunking_strategy="by_title",     # 타이틀 기준으로 텍스트 분할
        max_characters=4000,              # 최대 4000자로 블록 제한
        new_after_n_chars=3800,           # 3800자 이후 새 블록 생성
        combine_text_under_n_chars=2000,  # 2000자 이하는 결합
        extract_image_block_output_dir=path + "figures",  # 이미지 저장 경로 (구 image_output_dir_path)
    )


print("extract_pdf_elements 정의 완료")

# %%
# 4-2. 요소 분류
def categorize_elements(raw_pdf_elements):
    """
    PDF에서 추출한 요소들을 테이블과 텍스트로 분류합니다.
    raw_pdf_elements: unstructured.documents.elements 리스트
    """
    tables = []
    texts = []
    for element in raw_pdf_elements:
        if "unstructured.documents.elements.Table" in str(type(element)):
            tables.append(str(element))   # 테이블 요소
        elif "unstructured.documents.elements.CompositeElement" in str(type(element)):
            texts.append(str(element))    # 텍스트 요소
    return texts, tables

# %%
# 4-3. 추출 실행
start = time.time()

raw_pdf_elements = extract_pdf_elements(fpath, fname)
texts, tables = categorize_elements(raw_pdf_elements)

print(f"추출 완료 — {time.time() - start:.1f}초 소요")
print("전체 요소:", len(raw_pdf_elements))
print("텍스트 블록:", len(texts))
print("표 블록   :", len(tables))

# %%
# 요소 타입별 개수
for element_type, count in Counter(type(el).__name__ for el in raw_pdf_elements).most_common():
    print(f"{element_type:22s}: {count}개")

# %%
# 추출된 이미지 확인
from IPython.display import Image, display

image_files = sorted(
    f for f in figures_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")
)
print(f"추출된 이미지: {len(image_files)}개")
for f in image_files[:10]:
    print(f"  {f.name}  ({f.stat().st_size // 1024} KB)")

if image_files:
    display(Image(filename=str(image_files[0]), width=500))

# %%
# 4-4. 텍스트 분할 | chunk_size=2000 토큰, chunk_overlap=200: 블록 경계에서 문맥이 끊기지 않도록 겹쳐 자름
text_splitter = CharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=2000, chunk_overlap=200
)

joined_texts = " ".join(texts)
texts_2k_token = text_splitter.split_text(joined_texts)

print("원본 블록 수  :", len(texts))
print("분할 후 블록 수:", len(texts_2k_token))
print(type(texts_2k_token))
print()
print(texts_2k_token[0][:300])

# %%
# 추출 결과 저장 (커널 재시작 시 다시 추출하지 않도록)
processed_dir.mkdir(parents=True, exist_ok=True)

with open(processed_dir / "extracted.pkl", "wb") as f:
    pickle.dump({"texts": texts, "tables": tables, "texts_2k_token": texts_2k_token}, f)

print("저장 완료:", processed_dir / "extracted.pkl")
