import os
import requests
from tqdm import tqdm
import zipfile
import time
import sys
from datetime import datetime

# Configuration
target_dir = "/DATA/arnav/tissuenet/imgs"
urls_file = "/home/arnav/work/data-medical/tissue_net/urls.txt"
os.makedirs(target_dir, exist_ok=True)

# Log setup
log_path = os.path.join(target_dir, f"download_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
log_file = open(log_path, "a", buffering=1)  # line-buffered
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

# Retry configuration
MAX_RETRIES = 5
CHUNK_SIZE = 1024 * 1024  # 1 MB chunks
LOG_INTERVAL = 200 * 1024 * 1024  # 200 MB


def download_file(url, dest_folder):
    """Download file with CLI progress bar + log updates every 200 MB."""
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

    # Retry loop
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with requests.get(url, headers=resume_header, stream=True, timeout=120) as r:
                if r.status_code == 416:
                    os.rename(temp_filename, local_filename)
                    return local_filename

                r.raise_for_status()

                total = int(r.headers.get("Content-Length", 0)) + pos
                mode = "ab" if pos else "wb"
                bytes_since_log = 0  # Track bytes for log updates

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
                            f.write(chunk)
                            pbar.update(len(chunk))

                            # Update log every 200 MB
                            bytes_since_log += len(chunk)
                            if bytes_since_log >= LOG_INTERVAL:
                                downloaded_mb = (pos + pbar.n) / (1024 ** 2)
                                log(f"⬆️  {os.path.basename(local_filename)} downloaded {downloaded_mb:.2f} MB")
                                bytes_since_log = 0

            os.rename(temp_filename, local_filename)
            msg = f"✅ Download complete: {local_filename}"
            print(msg)
            log(msg)
            return local_filename

        except (requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout) as e:
            msg = f"\n⚠️  Connection error on attempt {attempt}/{MAX_RETRIES}: {e}"
            print(msg)
            log(msg)
            print("Retrying in 30 seconds...\n")
            log("Retrying in 30 seconds...")
            time.sleep(30)
        except Exception as e:
            msg = f"\n❌ Unexpected error: {e}"
            print(msg)
            log(msg)
            raise

    raise Exception(f"❌ Failed to download {url} after {MAX_RETRIES} attempts.")


# Read URLs
with open(urls_file, "r") as f:
    urls = [line.strip() for line in f if line.strip()]

# Download files
for url in urls:
    try:
        filepath = download_file(url, target_dir)
        msg = f"✅ Finished: {filepath}\n"
        print(msg)
        log(msg)

        # Extract ZIPs after download
        if filepath.endswith(".zip"):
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
    except Exception as e:
        msg = f"❌ Skipping {url} due to repeated errors: {e}\n"
        print(msg)
        log(msg)

print("="*80)
msg = f"✅ All downloads attempted. Log saved to {log_path}"
print(msg)
log(msg)
print("="*80)
log_file.close()