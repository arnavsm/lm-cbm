# import openslide

# slide = openslide.OpenSlide("/DATA/arnav/tissuenet/fully_annotated_biopsies_images/images/S01_B0242.tif")

# print("Level count:", slide.level_count)
# print("Level dimensions:", slide.level_dimensions)
# print("Downsamples:", slide.level_downsamples)
# print("Properties:")
# for k, v in slide.properties.items():
#     print(f"{k}: {v}")

import tifffile as tiff
import os

data_dir = "/DATA/arnav/tissuenet/fully_annotated_biopsies_images/images"
file_path = os.path.join(data_dir,"S01_B0242.tif" )

with tiff.TiffFile(file_path) as tif:
    print("Pages:", len(tif.pages))
    print("Image shape:", tif.pages[0].shape)
    print("Dtype:", tif.pages[0].dtype)
    print("Tags:")
    for tag in tif.pages[0].tags.values():
        print(tag.name, tag.value)