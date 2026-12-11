"""Download WikiText-2 (train/valid/test.txt, ~13 MB total) from pytorch/examples into data/.

Run:  python get_data.py      (skips files that already exist)
The target folder can be changed with the CG_DATA environment variable, as in model.py.
"""
import os, urllib.request
from model import DATA

URL = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/{}.txt"

os.makedirs(DATA, exist_ok=True)
for split in ("train", "valid", "test"):
    dst = os.path.join(DATA, split + ".txt")
    if os.path.exists(dst):
        print("exists  ", dst)
        continue
    urllib.request.urlretrieve(URL.format(split), dst + ".tmp")
    os.replace(dst + ".tmp", dst)
    print("saved   ", dst, "(%.1f MB)" % (os.path.getsize(dst) / 1e6))
