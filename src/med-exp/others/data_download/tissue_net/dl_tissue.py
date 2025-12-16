import os
import requests
from tqdm import tqdm
import zipfile
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import IncompleteRead

# ================== CONFIGURATION ==================
target_dir = "/DATA/arnav/tissuenet/imgs"
urls_file = "/home/arnav/work/data-medical/tissue_net/urls.txt"
os.makedirs(target_dir, exist_ok=True)

MAX_RETRIES = 10
CHUNK_SIZE = 1024 * 1024  # 1 MB
LOG_INTERVAL = 200 * 1024 * 1024  # 200 MB
MAX_WORKERS = 4  # parallel downloads
TIMEOUT = (10, 600)  # connect timeout = 10s, read timeout = 10 min
# ====================================================

# ================== LOGGING SETUP ==================
log_path = os.path.join(target_dir, f"download_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
log_file = open(log_path, "a", buffering=1)

def log(msg):
    log_file.write(msg + "\n")
    log_file.flush()

print("="*80)
print(f"📅 Download session started at {datetime.now()}")
print(f"Target directory: {target_dir}")
print(f"URLs file: {urls_file}")
print("="*80)
log("="*80)
log(f"📅 Download session started at {datetime.now()}")
log(f"Target directory: {target_dir}")
log(f"URLs file: {urls_file}")
log("="*80)
# ====================================================

# ================== DOWNLOAD FUNCTION ==================
def download_file(url, dest_folder):
    """Download file with resume + tqdm CLI + log updates every 200MB."""
    local_filename = os.path.join(dest_folder, url.split("/")[-1])
    temp_filename = local_filename + ".part"

    resume_header = {}
    pos = 0
    if os.path.exists(temp_filename):
        pos = os.path.getsize(temp_filename)
        resume_header = {"Range": f"bytes={pos}-"}
        msg = f"⏯️  Resuming {os.path.basename(local_filename)} from {pos / (1024 ** 2):.2f} MB"
        print(msg)
        log(msg)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with requests.get(url, headers=resume_header, stream=True, timeout=TIMEOUT) as r:
                if r.status_code == 416:  # already fully downloaded
                    os.rename(temp_filename, local_filename)
                    return local_filename

                r.raise_for_status()
                total = int(r.headers.get("Content-Length", 0)) + pos
                mode = "ab" if pos else "wb"
                bytes_since_log = 0

                with open(temp_filename, mode) as f, tqdm(
                    total=total,
                    initial=pos,
                    unit="B",
                    unit_scale=True,
                    desc=os.path.basename(local_filename),
                    ascii=True,
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                        if chunk:
                            try:
                                f.write(chunk)
                                pbar.update(len(chunk))
                                bytes_since_log += len(chunk)
                                if bytes_since_log >= LOG_INTERVAL:
                                    downloaded_mb = (pos + pbar.n) / (1024 ** 2)
                                    log(f"⬆️  {os.path.basename(local_filename)} downloaded {downloaded_mb:.2f} MB")
                                    bytes_since_log = 0
                            except IncompleteRead as e:
                                log(f"⚠️  IncompleteRead encountered: {e}. Continuing download...")
                                continue

            os.rename(temp_filename, local_filename)
            msg = f"✅ Download complete: {local_filename}"
            print(msg)
            log(msg)
            return local_filename

        except (requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                IncompleteRead) as e:
            wait = min(120, 5 * 2 ** (attempt - 1))  # exponential backoff up to 2 min
            msg = f"\n⚠️  Connection error on attempt {attempt}/{MAX_RETRIES} for {url}: {e}\nRetrying in {wait}s..."
            print(msg)
            log(msg)
            time.sleep(wait)
        except Exception as e:
            msg = f"\n❌ Unexpected error for {url}: {e}"
            print(msg)
            log(msg)
            raise

    raise Exception(f"❌ Failed to download {url} after {MAX_RETRIES} attempts.")
# ========================================================

# ================== READ URLS ==================
with open(urls_file, "r") as f:
    urls = [line.strip() for line in f if line.strip()]
# ==================================================

# ================== PARALLEL DOWNLOAD ==================
def process_file(url):
    """Download and extract ZIP if needed."""
    try:
        filepath = download_file(url, target_dir)

        # Extract ZIPs
        if filepath and filepath.endswith(".zip"):
            try:
                with zipfile.ZipFile(filepath, "r") as zip_ref:
                    zip_ref.extractall(target_dir)
                msg = f"📦 Extracted {filepath} → {target_dir}\n"
                print(msg)
                log(msg)
            except zipfile.BadZipFile:
                msg = f"❌ Corrupted ZIP file: {filepath}\n"
                print(msg)
                log(msg)

        return filepath
    except Exception as e:
        msg = f"❌ Skipping {url} due to repeated errors: {e}\n"
        print(msg)
        log(msg)
        return None

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    future_to_url = {executor.submit(process_file, url): url for url in urls}
    for future in as_completed(future_to_url):
        _ = future.result()  # all logging handled inside
# ========================================================

print("="*80)
msg = f"✅ All downloads attempted. Log saved to {log_path}"
print(msg)
log(msg)
print("="*80)
log_file.close()