import os
import random
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd
import torch
from facenet_pytorch.models.inception_resnet_v1 import InceptionResnetV1
from facenet_pytorch.models.mtcnn import MTCNN
from sklearn.metrics import det_curve
import numpy as np
from corrRise.corrRISE import import_and_process_image, extract_embedding, generate_mask_set, corrRISE
from dotenv import load_dotenv


def import_and_process_image(path, mtcnn):
    img = Image.open(path)
    face = np.array(mtcnn(img))
    face = np.moveaxis(face, 0, -1)
    return face

def extract_embedding(face, extractor, tolist=True):

    face = torch.Tensor(np.moveaxis(face, -1, 0))
    face = face.unsqueeze(0).to('cuda')

    with torch.no_grad():
        embedding = extractor(face)

    embedding = embedding / embedding.norm(dim=1, keepdim=True)

    if tolist:
        return embedding.squeeze().cpu().tolist()
    else:
        return embedding.squeeze()


if __name__ == "__main__":

    load_dotenv(".env")

    mtcnn = MTCNN(image_size=160, device=torch.device("cuda"))
    extractor = InceptionResnetV1(pretrained="vggface2", device=torch.device("cuda")).eval()
    cos_sim = torch.nn.CosineSimilarity(dim=0, eps=1e-6)

    dataset_path = os.getenv("CASIA_FACE_PATH")

    # metadata creation
    # -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- --  -- - -- -- -- -- - - -- - - - -- --
    num_trials_per_identity = 20
    evaluation_metadata = []
    ids = os.listdir(dataset_path)
    ids_paths = [os.path.join(dataset_path, id) for id in ids]

    ids_iter = [(id, id_path) for id, id_path in zip(ids, ids_paths)]

    for id_iter in tqdm(ids_iter):
        id, id_path = id_iter
        for it in range(num_trials_per_identity):
            try:
                selected_files = random.sample(os.listdir(id_path), 2)
                filepath_1 = os.path.join(id_path, selected_files[0])
                filepath_2 = os.path.join(id_path, selected_files[1])

                evaluation_metadata.append([id, id, 1, filepath_1, filepath_2])

                while True:
                    impostor_id, impostor_id_path = random.choice(ids_iter)
                    if impostor_id != id:
                        break

                impostor_file = random.choice(os.listdir(impostor_id_path))
                impostor_filepath = os.path.join(impostor_id_path, impostor_file)

                evaluation_metadata.append([id, impostor_id, 0, filepath_1, impostor_filepath])

            except Exception as e:
                print(e)

    evaluation_df = pd.DataFrame(evaluation_metadata, columns=["id1", "id2", "is_genuine", "filepath_1", "filepath_2"])

    # biometric evaluation
    # -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- --  -- - -- -- -- -- - - -- - - - -- --
    successfull = 0
    score_list = []
    for row in tqdm(evaluation_df.iterrows(), total=len(evaluation_df)):
        # for row in tqdm(evaluation_df.iterrows(), total=100):
        try:
            image1 = import_and_process_image(path=row[1]["filepath_1"], mtcnn=mtcnn)
            image2 = import_and_process_image(path=row[1]["filepath_2"], mtcnn=mtcnn)

            successfull += 1
            embedding1 = extract_embedding(image1, extractor, tolist=False)
            embedding2 = extract_embedding(image2, extractor, tolist=False)

            cos_score = cos_sim(embedding1, embedding2).item()
            L2_score = torch.dist(embedding1, embedding2, p=2).item()
            score_list.append([cos_score, L2_score])

        except Exception as e:
            print(e)

            score_list.append([None, None])
    print(successfull)
    score_list = np.array(score_list).T
    print(score_list.shape)
    evaluation_df["cos_score"] = score_list[0, :]
    evaluation_df["L2_score"] = score_list[1, :]

    print(evaluation_df.head())
    evaluation_df.to_csv("./CASIA_scripts/casia_face_evaluation_2.csv")


    # thresholds
    # -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- --  -- - -- -- -- -- - - -- - - - -- --
    # evaluation_df = pd.read_csv("casia_face_evaluation_2.csv")
    positive_scores = np.array(evaluation_df["cos_score"].loc[evaluation_df["is_genuine"] == 1], dtype=np.float64)
    negative_scores = np.array(evaluation_df["cos_score"].loc[evaluation_df["is_genuine"] == 0], dtype=np.float64)

    positive_scores = positive_scores[~np.isnan(positive_scores)]
    negative_scores = negative_scores[~np.isnan(negative_scores)]

    # plt.hist(positive_scores, bins=128, range=(-1, 1), alpha=0.5)
    # plt.hist(negative_scores, bins=128, range=(-1, 1), alpha=0.5)
    # plt.grid()
    # plt.show()
    from sklearn.metrics import det_curve

    y_score = np.append(positive_scores, negative_scores, axis=0)
    y_true = np.append(np.ones(len(positive_scores)), np.zeros(len(negative_scores)))

    fpr, fnr, thresholds = det_curve(y_true=y_true, y_score=y_score)

    A = 1000.0
    idx_fpr = np.where(fpr <= A * fnr)[0]
    idx_fnr = np.where(fnr >= A * fpr)[0]

    threshold_bottom = thresholds[idx_fpr[0]] if len(idx_fpr) else None
    threshold_top = thresholds[idx_fnr[0]] if len(idx_fnr) else None

    uncertainty_thresholds = {
        "threshold_bottom": threshold_bottom,
        "threshold_top": threshold_top,
    }

    import json

    with open("./CASIA_scripts/uncertainty_thresholds.json", 'w') as fp:
        json.dump(uncertainty_thresholds, fp)





