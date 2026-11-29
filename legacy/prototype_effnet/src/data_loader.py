import os
import pandas as pd
from sklearn.model_selection import train_test_split


# =========================================
# 1. LOAD AND PREPARE DATA
# =========================================
def load_and_prepare_data(csv_path, image_folder):
    """
    Loads ODIR dataset and converts it into
    image-level dataframe (left + right eyes)
    """

    df = pd.read_excel(csv_path)

    rows = []

    for idx, row in df.iterrows():
        patient_id = row["ID"]
        age = row["Patient Age"]

        left_img = row["Left-Fundus"]
        right_img = row["Right-Fundus"]

        # left eye
        if pd.notna(left_img):
            rows.append({
                "patient_id": patient_id,
                "image": left_img,
                "age": age
            })

        # right eye
        if pd.notna(right_img):
            rows.append({
                "patient_id": patient_id,
                "image": right_img,
                "age": age
            })

    dataset_df = pd.DataFrame(rows)

    # clean filenames
    dataset_df["image"] = dataset_df["image"].str.strip()

    # create full path
    dataset_df["image_path"] = dataset_df["image"].apply(
        lambda x: os.path.join(image_folder, x)
    )

    # remove missing images
    dataset_df = dataset_df[
        dataset_df["image_path"].apply(os.path.exists)
    ]

    # remove invalid ages
    dataset_df = dataset_df[
        (dataset_df["age"] > 0) & (dataset_df["age"] < 100)
    ]

    return dataset_df


# =========================================
# 2. TRAIN / VALIDATION SPLIT
# =========================================
def split_data(dataset_df, test_size=0.2):
    """
    Splits data based on patient_id (prevents leakage)
    """

    patients = dataset_df["patient_id"].unique()

    train_patients, val_patients = train_test_split(
        patients, test_size=test_size, random_state=42
    )

    train_df = dataset_df[
        dataset_df["patient_id"].isin(train_patients)
    ]

    val_df = dataset_df[
        dataset_df["patient_id"].isin(val_patients)
    ]

    return train_df, val_df


# =========================================
# 3. COMPLETE PIPELINE FUNCTION
# =========================================
def prepare_data(csv_path, image_folder):
    """
    Full pipeline:
    load → clean → split
    """

    dataset_df = load_and_prepare_data(csv_path, image_folder)

    train_df, val_df = split_data(dataset_df)

    print("Total samples:", len(dataset_df))
    print("Train samples:", len(train_df))
    print("Validation samples:", len(val_df))

    return train_df, val_df