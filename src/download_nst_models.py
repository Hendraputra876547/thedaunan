import os
import urllib.request
from tqdm import tqdm

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_models():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "..", "models", "nst")
    os.makedirs(models_dir, exist_ok=True)
    
    # URL model Fast NST asli dari paper ECCV16 (Johnson et al.)
    urls = {
        "starry_night.t7": "https://cs.stanford.edu/people/jcjohns/fast-neural-style/models/eccv16/starry_night.t7",
        "mosaic.t7": "https://cs.stanford.edu/people/jcjohns/fast-neural-style/models/eccv16/mosaic.t7",
        "la_muse.t7": "https://cs.stanford.edu/people/jcjohns/fast-neural-style/models/eccv16/la_muse.t7",
        "the_wave.t7": "https://cs.stanford.edu/people/jcjohns/fast-neural-style/models/eccv16/the_wave.t7"
    }
    
    print(f"Mengunduh model Fast Neural Style Transfer ke {models_dir} ...\n")
    
    for filename, url in urls.items():
        file_path = os.path.join(models_dir, filename)
        if os.path.exists(file_path):
            print(f"[OK] {filename} sudah ada. Melewati...")
            continue
            
        print(f"Mengunduh {filename}...")
        try:
            with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=filename) as t:
                urllib.request.urlretrieve(url, filename=file_path, reporthook=t.update_to)
            print(f"Berhasil mengunduh {filename}!\n")
        except Exception as e:
            print(f"Gagal mengunduh {filename}: {e}\n")
            
    print("Semua model NST siap digunakan!")

if __name__ == "__main__":
    download_models()
