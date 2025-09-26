import json
import random 
import pickle 
import numpy as np

all_instances_train = json.load(open("../preprocessed/instances_train2014.json"))
all_instances_val = json.load(open("../preprocessed/instances_val2014.json"))
concept_names = all_instances_train['categories']

concepts_by_image = {}
all_concepts = [i['id'] for i in concept_names]

concepts_by_image_val = {}

image_id_to_location = {}

for i in all_instances_train['images'] + all_instances_val['images']:
    image_id_to_location[i['id']] = i['file_name']

for i in all_instances_train['annotations']:
    img_id = i['image_id']
    category_id = i['category_id']
    
    if img_id not in concepts_by_image:
        concepts_by_image[img_id] = set() 
    
    concepts_by_image[img_id].add(category_id)

for i in all_instances_val['annotations']:
    img_id = i['image_id']
    category_id = i['category_id']
    
    if img_id not in concepts_by_image_val:
        concepts_by_image_val[img_id] = set() 
    
    concepts_by_image_val[img_id].add(category_id)


num_images = 0
train_pkl = []
val_pkl = []
test_pkl = []

min_concept = 0
max_concept = 1

tries = 0

while not(1500 <= num_images <= 2500 and min_concept > 0.05 and max_concept < 0.5):
    train_data_points = []
    test_data_points = []
    num_concepts = 10
    rand_concepts = random.sample(all_concepts,num_concepts)
    rand_concepts = set(rand_concepts)
    sorted_rand_concepts = sorted(list(rand_concepts))
    K = 2

    num_images = 0
    freq_by_concept = np.zeros(num_concepts)

    for i in concepts_by_image:
        score = int(len(concepts_by_image[i].intersection(rand_concepts)) >= K)
        num_images += score 

        if score == 1:
            train_data_points.append(i)
            freq_by_concept += np.array([int(j in concepts_by_image[i]) for j in sorted_rand_concepts])

    if len(train_data_points) > 0:
        freq_by_concept /= len(train_data_points)
    min_concept = np.min(freq_by_concept)
    max_concept = np.max(freq_by_concept)

    for i in concepts_by_image_val:
        score = int(len(concepts_by_image_val[i].intersection(rand_concepts)) >= K)

        if score == 1:
            test_data_points.append(i)

    tries += 1

    if tries%10 == 0:
        print("Tried {}, min_concept {}, max_concept {}".format(tries,min_concept,max_concept))


concepts = sorted(list(rand_concepts))
print("Concepts are {}".format(concepts))
print("Concept names have length {}".format(len(concept_names)))

train_data_points = list(train_data_points)
val_data_points = train_data_points[-len(train_data_points)//5:]
train_data_points = train_data_points[:-len(train_data_points)//5]

smallest_indices = np.argsort(freq_by_concept)[:7]

for i in train_data_points:
    attribute_labels = [int(concept in concepts_by_image[i]) for concept in concepts]
    class_label = int(np.sum(np.array(attribute_labels)[smallest_indices])>0)

    d = {
        'id': i, 'img_path': 'coco/images/{}'.format(image_id_to_location[i]),
         'class_label': class_label, 
        'attribute_label': attribute_labels, 
    }
    train_pkl.append(d)

for i in val_data_points:
    attribute_labels = [int(concept in concepts_by_image[i]) for concept in concepts]
    class_label = int(np.sum(np.array(attribute_labels)[smallest_indices])>0)
    
    d = {
        'id': i, 'img_path': 'coco/images/{}'.format(image_id_to_location[i]),
         'class_label': class_label, 
        'attribute_label': attribute_labels, 
    }
    val_pkl.append(d)


for i in test_data_points:
    attribute_labels = [int(concept in concepts_by_image_val[i]) for concept in concepts]
    class_label = int(np.sum(np.array(attribute_labels)[smallest_indices])>0)
    
    d = {
        'id': i, 'img_path': 'coco/images/{}'.format(image_id_to_location[i]),
         'class_label': class_label, 
        'attribute_label': attribute_labels, 
    }
    test_pkl.append(d)

print("There are {} train, {} val, and {} test points".format(len(train_data_points),len(val_data_points),len(test_data_points)))
print("Length of train {}, val {}, test {}".format(len(train_pkl),len(val_pkl),len(test_pkl)))

pickle.dump(train_pkl,open("../preprocessed/train.pkl","wb"))
pickle.dump(val_pkl,open("../preprocessed/val.pkl","wb"))
pickle.dump(test_pkl,open("../preprocessed/test.pkl","wb"))
pickle.dump(concepts,open("../preprocessed/concepts.pkl","wb"))
