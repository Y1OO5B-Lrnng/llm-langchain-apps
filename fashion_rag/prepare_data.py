from pathlib import Path
from datasets import load_dataset

N = 30  # 교안의 build_collection은 최대 24장만 쓰므로 30장이면 충분
out = Path("fashion_dataset")
out.mkdir(exist_ok=True)

# streaming=True: 데이터셋 전체(수 GB)를 받지 않고 필요한 만큼만 읽음
ds = load_dataset("detection-datasets/fashionpedia", split="train", streaming=True)

for i, example in enumerate(ds.take(N), start=1):
    path = out / f"image_{i}.png"
    if not path.exists():
        example["image"].convert("RGB").save(path, format="PNG")
    print("저장:", path)
