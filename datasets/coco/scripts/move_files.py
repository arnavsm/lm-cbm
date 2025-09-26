import pickle

import shutil

def copy_file(source, destination):
    shutil.copy(source, destination)

file_names = ["train","val","test"]

for split in file_names:
	f = pickle.load(open("../preprocessed/"+split+".pkl","rb"))

	for j in f:
		intended_image_location = "../../"+j['img_path']
		file_name = j['img_path'].split("/")[-1]
		loc = "train"
		if split == "test":
			loc = "val"
		current_image_location  = "../images/{}/{}".format(loc,file_name)
		copy_file(current_image_location,intended_image_location)
print("Copied all files")
