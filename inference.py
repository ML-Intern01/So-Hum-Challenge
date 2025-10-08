# -*- coding: utf-8 -*-
"""
Created on Mon Sep 29 15:01:51 2025

@author: AIML
"""




# Using ONNX formate
import os
import numpy as np
import pandas as pd
import librosa
import scipy.signal as signal
import onnxruntime as ort
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import label_binarize


MODEL_PATH = "/app/bilstm_best_epoch_30.onnx"      
TEST_META_PATH = "/test_input/Test_data.csv"      
OUTPUT_FOLDER = "/output"                          

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

CLASS_NAMES = ["HS", "LS", "Noise"]
DESIRED_SR = 1000
CHUNK_SIZE = 5          # seconds
N_MELS = 128
LOW_PASS = 20
HIGH_PASS = 450
ORDER = 4

#  BANDPASS FILTER
def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = signal.butter(order, [low, high], btype='band')
    return signal.filtfilt(b, a, data)

# PREPROCESS CHUNK 
def preprocess_chunk(y_chunk):
    y = butter_bandpass_filter(y_chunk, LOW_PASS, HIGH_PASS, DESIRED_SR, order=ORDER)
    y = (y - np.mean(y)) / (np.std(y) + 1e-9)
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=DESIRED_SR, n_mels=N_MELS, n_fft=256, hop_length=128
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    return np.expand_dims(mel_db.T.astype(np.float32), axis=0)  # shape: [1, time, features]

# PREDICT FULL AUDIO 
def predict_full_audio(audio_path, session, chunk_size=CHUNK_SIZE):
    y, sr = librosa.load(audio_path, sr=None)
    if sr != DESIRED_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=DESIRED_SR)
        sr = DESIRED_SR

    step = sr * chunk_size
    predictions_list = []

    for start in range(0, len(y), step):
        chunk = y[start:start+step]
        if len(chunk) < step:
            chunk = np.pad(chunk, (0, step - len(chunk)))
        input_data = preprocess_chunk(chunk)
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: input_data})
        predictions_list.append(outputs[0][0])  # [num_classes]

    predictions_avg = np.mean(predictions_list, axis=0)
    predicted_class = np.argmax(predictions_avg)
    confidence = predictions_avg[predicted_class]
    return CLASS_NAMES[predicted_class], confidence, predictions_avg

# MAIN 
if __name__ == "__main__":
    # Load ONNX model
    session = ort.InferenceSession(MODEL_PATH)

    # Load test metadata
    meta_df = pd.read_csv(TEST_META_PATH, encoding='utf-8', engine='python')

    audio_files = []
    y_true = []
    predictions = []
    prob_scores = []

    for _, row in meta_df.iterrows():
        audio_path = row['audio_path']  # use full path directly
        audio_name = row['audio_name']
        label = row['class']

        if not os.path.exists(audio_path):
            print(f"Warning: File not found: {audio_path}")
            continue

        pred_label, confidence, probs = predict_full_audio(audio_path, session)
        audio_files.append(audio_name)
        y_true.append(label)
        predictions.append(pred_label)
        prob_scores.append(probs)

    if len(audio_files) == 0:
        print("No audio files were loaded. Please check paths in the CSV.")
        exit()

    # METRICS 
    acc = accuracy_score(y_true, predictions)
    f1 = f1_score(y_true, predictions, average='macro')
    precision = precision_score(y_true, predictions, average='macro', zero_division=0)
    recall = recall_score(y_true, predictions, average='macro', zero_division=0)

    # AUC-ROC
    y_true_bin = label_binarize(y_true, classes=CLASS_NAMES)
    try:
        y_pred_probs = np.array([p if isinstance(p, np.ndarray) else np.array([1 if c==CLASS_NAMES.index(p) else 0 for c in range(len(CLASS_NAMES))]) for p in prob_scores])
        auc_roc = roc_auc_score(y_true_bin, y_pred_probs, average='macro', multi_class='ovo')
    except:
        auc_roc = np.nan

    #  SAVE RESULTS 
    df_pred = pd.DataFrame({
        "audio_name": audio_files,
        "prob_score": prob_scores,
        "ground_truth": y_true,
        "predicted": predictions
    })

    df_metrics = pd.DataFrame([{
        "accuracy": acc,
        "f1_score": f1,
        "precision": precision,
        "recall": recall,
        "auc_roc": auc_roc
    }])


    # Save predictions
    pred_file = os.path.join(OUTPUT_FOLDER, "test_predictions.csv")
    df_pred.to_csv(pred_file, index=False)

    # Save metrics
    metrics_file = os.path.join(OUTPUT_FOLDER, "test_metrics.csv")
    df_metrics.to_csv(metrics_file, index=False)

    print(f"Inference completed.\nPredictions saved to {pred_file}\nMetrics saved to {metrics_file}")



