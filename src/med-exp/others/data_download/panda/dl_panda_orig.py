# import kagglehub

# kagglehub.competition_download('prostate-cancer-grade-assessment')
import os

# Target directory
target_dir = "/DATA/arnav/panda"
os.makedirs(target_dir, exist_ok=True)

# Download competition dataset directly into /DATA/arnav/panda
os.system("kaggle competitions download -c prostate-cancer-grade-assessment -p /DATA/arnav/panda --force")

# Unzip dataset inside /DATA/arnav/panda
os.system("unzip -o /DATA/arnav/panda/prostate-cancer-grade-assessment.zip -d /DATA/arnav/panda")