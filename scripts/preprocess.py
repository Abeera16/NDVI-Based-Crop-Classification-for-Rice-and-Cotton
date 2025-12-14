from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
import pandas as pd
from src.utils import separate_features_label
from src.preprocessing import normalize_features, label_encoding, smote
from src.preprocessing import remove_outliers
from zipfile import ZipFile

def preprocess_data():
    # unzip the data file
    file_name = "data/raw/Crop-dataset.zip"
    with ZipFile(file_name, 'r') as zip:
        print('Extracting all the files now...')
        zip.extractall("data/raw/")
        print('Done extracting the files')
    
    # load the datasets
    print("Loading the datasets...")
    cotton_dataset_2021 = pd.read_csv('data/raw/Crop-dataset/Cotton/cotton2021.csv')
    cotton_dataset_2022 = pd.read_csv('data/raw/Crop-dataset/Cotton/cotton2022.csv')
    cotton_dataset_2023 = pd.read_csv('data/raw/Crop-dataset/Cotton/cotton2023.csv')
    rice_dataset_2021 = pd.read_csv('data/raw/Crop-dataset/Rice/rice2021.csv')
    rice_dataset_2022 = pd.read_csv('data/raw/Crop-dataset/Rice/rice2022.csv')
    rice_dataset_2023 = pd.read_csv('data/raw/Crop-dataset/Rice/rice2023.csv')
    
    # add the label column
    for df in [cotton_dataset_2021, cotton_dataset_2022, cotton_dataset_2023]:
        df['label'] = 'cotton'
    for df in [rice_dataset_2021, rice_dataset_2022, rice_dataset_2023]:
        df['label'] = 'rice'
    
    # merge the cotton and rice datasets
    cotton_rice_2021 = pd.concat([cotton_dataset_2021, rice_dataset_2021], ignore_index=True)
    cotton_rice_2022 = pd.concat([cotton_dataset_2022, rice_dataset_2022], ignore_index=True)
    cotton_rice_2023 = pd.concat([cotton_dataset_2023, rice_dataset_2023], ignore_index=True)
    
    # create the 3 splits
    print("Creating the 3 splits...")
    dataset_2021_22 = pd.concat([cotton_rice_2021, cotton_rice_2022], ignore_index=True)
    dataset_2021_23 = pd.concat([cotton_rice_2021, cotton_rice_2023], ignore_index=True)
    dataset_2022_23 = pd.concat([cotton_rice_2022, cotton_rice_2023], ignore_index=True)
    
    # separate features and label
    print("Separating features and label...")
    X_2021_22, y_2021_22 = separate_features_label(dataset_2021_22)
    X_2021_23, y_2021_23 = separate_features_label(dataset_2021_23)
    X_2022_23, y_2022_23 = separate_features_label(dataset_2022_23)
    X_2021, y_2021 = separate_features_label(cotton_rice_2021)
    X_2022, y_2022 = separate_features_label(cotton_rice_2022)
    X_2023, y_2023 = separate_features_label(cotton_rice_2023)

    # Preprocess: SMOTE and outlier removal only for train splits!
    print("Preprocessing and balancing the training splits ONLY...")
    # 2021-22: train = X_2021_22/y_2021_22, test = X_2023/y_2023
    X_train_21_22, y_train_21_22 = remove_outliers(X_2021_22, y_2021_22)
    X_train_21_22, y_train_21_22 = smote(X_train_21_22, y_train_21_22)
    X_test_21_22, y_test_21_22 = X_2023, y_2023  # No outlier removal or SMOTE on test
    scaler_21_22 = StandardScaler()
    X_train_scaled_21_22 = scaler_21_22.fit_transform(X_train_21_22)
    X_test_scaled_21_22 = scaler_21_22.transform(X_test_21_22)
    encoder_21_22 = LabelEncoder()
    y_train_encoded_21_22 = encoder_21_22.fit_transform(y_train_21_22)
    y_test_encoded_21_22 = encoder_21_22.transform(y_test_21_22)

    # 2021-23: train = X_2021_23/y_2021_23, test = X_2022/y_2022
    X_train_21_23, y_train_21_23 = remove_outliers(X_2021_23, y_2021_23)
    X_train_21_23, y_train_21_23 = smote(X_train_21_23, y_train_21_23)
    X_test_21_23, y_test_21_23 = X_2022, y_2022  # No outlier removal or SMOTE on test
    scaler_21_23 = StandardScaler()
    X_train_scaled_21_23 = scaler_21_23.fit_transform(X_train_21_23)
    X_test_scaled_21_23 = scaler_21_23.transform(X_test_21_23)
    encoder_21_23 = LabelEncoder()
    y_train_encoded_21_23 = encoder_21_23.fit_transform(y_train_21_23)
    y_test_encoded_21_23 = encoder_21_23.transform(y_test_21_23)

    # 22-23: train = X_2022_23/y_2022_23, test = X_2021/y_2021
    X_train_22_23, y_train_22_23 = remove_outliers(X_2022_23, y_2022_23)
    X_train_22_23, y_train_22_23 = smote(X_train_22_23, y_train_22_23)
    X_test_22_23, y_test_22_23 = X_2021, y_2021  # No outlier removal or SMOTE on test
    scaler_22_23 = StandardScaler()
    X_train_scaled_22_23 = scaler_22_23.fit_transform(X_train_22_23)
    X_test_scaled_22_23 = scaler_22_23.transform(X_test_22_23)
    encoder_22_23 = LabelEncoder()
    y_train_encoded_22_23 = encoder_22_23.fit_transform(y_train_22_23)
    y_test_encoded_22_23 = encoder_22_23.transform(y_test_22_23)

    # For individual years (for reference/future test sets - no outlier removal)
    scaler = StandardScaler()
    X_scaled_21 = scaler.fit_transform(X_2021)
    X_scaled_22 = scaler.transform(X_2022)
    X_scaled_23 = scaler.transform(X_2023)
    encoder = LabelEncoder()
    y_encoded_21 = encoder.fit_transform(y_2021)
    y_encoded_22 = encoder.transform(y_2022)
    y_encoded_23 = encoder.transform(y_2023)

    return (
        X_train_scaled_21_22, X_test_scaled_21_22, y_train_encoded_21_22, y_test_encoded_21_22,
        X_train_scaled_21_23, X_test_scaled_21_23, y_train_encoded_21_23, y_test_encoded_21_23,
        X_train_scaled_22_23, X_test_scaled_22_23, y_train_encoded_22_23, y_test_encoded_22_23,
        X_scaled_21, y_encoded_21, X_scaled_22, y_encoded_22, X_scaled_23, y_encoded_23
    )