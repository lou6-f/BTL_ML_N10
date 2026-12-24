from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from shutil import copyfileobj
from zipfile import ZipFile
import gzip
from src.preprocessing import DATA_RAW, main

def download(source):
    url, filename = source
    target = DATA_RAW / filename
    if target.exists():
        return
    archive = target.with_suffix('.download')
    with urlopen(url, timeout=120) as response, archive.open('wb') as out:
        copyfileobj(response, out)
    temporary = target.with_suffix('.part')
    with temporary.open('wb') as out:
        if filename.endswith('.csv'):
            with ZipFile(archive) as z, z.open('Womens Clothing E-Commerce Reviews.csv') as data:
                copyfileobj(data, out)
        else:
            with gzip.open(archive) as data:
                copyfileobj(data, out)
    temporary.replace(target)
    archive.unlink()

if __name__ == '__main__':
    DATA_RAW.mkdir(exist_ok=True, parents=True)
    sources = [
        ('https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz', 'All_Beauty.jsonl'),
        ('https://www.kaggle.com/api/v1/datasets/download/nicapotato/womens-ecommerce-clothing-reviews', 'Womens_Clothing_E-Commerce_Reviews.csv'),
    ]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(download, sources))
    main()
