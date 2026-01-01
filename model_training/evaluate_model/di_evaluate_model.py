import os
import torch
import numpy as np
import pandas as pd
import redis
from omegaconf import OmegaConf
import time
from tqdm import tqdm
import editdistance
import argparse
import boto3
import s3fs

from rnn_model import GRUDecoder
from evaluate_model_helpers import *
import torch.serialization

###############################################
# USER-DEFINED: monophone list (from user)
###############################################
MONO_LABELS = [
    'BLANK',
    'AA', 'AE', 'AH', 'AO', 'AW',
    'AY', 'B',  'CH', 'D', 'DH',
    'EH', 'ER', 'EY', 'F', 'G',
    'HH', 'IH', 'IY', 'JH', 'K',
    'L', 'M', 'N', 'NG', 'OW',
    'OY', 'P', 'R', 'S', 'SH',
    'T', 'TH', 'UH', 'UW', 'V',
    'W', 'Y', 'Z', 'ZH',
    ' | ',
]

MONO_N_CLASSES = len(MONO_LABELS)    # 41
P = MONO_N_CLASSES - 1               # 40 (BLANK 제외 monophones)


###############################################
# diphone → monophone 복원 함수
###############################################
def diphone_to_monophone_sequence(diphone_ids):
    """
    diphone_ids: list or numpy array of diphone IDs (int)
                 ID=0 은 CTC blank → 제거됨
                 ID>=1 은 diphone class
    Returns:
        monophone_ids: list of monophone IDs restored from diphone sequence
    """
    if len(diphone_ids) == 0:
        return []

    # diphone_id → (prev, next) 복원
    prev_list = []
    next_list = []

    for d in diphone_ids:
        prev = ((d - 1) // P) + 1
        nxt = ((d - 1) % P) + 1
        prev_list.append(prev)
        next_list.append(nxt)

    # monophone chain 복원:
    # [prev0, next0, next1, next2, ...]
    monophones = [prev_list[0]]
    monophones += next_list

    return monophones


###############################################
# diphone logits → monophone 문자열열로 변환
###############################################
def decode_diphone_logits_to_monophones(logits_np):
    """
    logits_np: [T, C] numpy array
               diphone classification logits
    Returns:
        monophone_str_list: ['AA','B','IY','S', ...]
    """
    # argmax over classes
    diphone_seq = np.argmax(logits_np, axis=-1)

    # remove CTC blanks (0)
    diphone_seq = [int(d) for d in diphone_seq if d != 0]

    # remove consecutive duplicates
    if len(diphone_seq) > 1:
        cleaned = [diphone_seq[0]]
        for x in diphone_seq[1:]:
            if x != cleaned[-1]:
                cleaned.append(x)
        diphone_seq = cleaned

    # convert diphone → monophone IDs
    mono_ids = diphone_to_monophone_sequence(diphone_seq)

    # bounds check
    mono_ids = [m for m in mono_ids if 0 <= m < MONO_N_CLASSES]

    # convert IDs → strings
    mono_strs = [MONO_LABELS[m] for m in mono_ids]

    return mono_strs


###############################################
# Argument parser
###############################################
parser = argparse.ArgumentParser(description='Evaluate diphone-trained RNN model (S3 version).')
parser.add_argument('--model_path', type=str, default='s3://4k-woody-btt/model-woody/checkpoints_diphone',
                    help='S3 path to pretrained model directory.')
parser.add_argument('--data_dir', type=str, default='s3://4k-woody-btt/4k/data/hdf5_data_final',
                    help='S3 path to dataset directory.')
parser.add_argument('--eval_type', type=str, default='test', choices=['val','test'],
                    help='Evaluation type.')
parser.add_argument('--csv_path', type=str, default='s3://4k-woody-btt/4k/data/t15_copyTaskData_description.csv',
                    help='Path to dataset metadata CSV.')
parser.add_argument('--gpu_number', type=int, default=0)
args = parser.parse_args()

###############################################
# Setup
###############################################
s3 = boto3.client("s3")
fs = s3fs.S3FileSystem()

model_path = args.model_path
data_dir  = args.data_dir
eval_type = args.eval_type

# Load metadata CSV
b2txt_csv_df = pd.read_csv(args.csv_path)

# Load args.yaml
args_path = model_path.rstrip("/") + "/args.yaml"
print("Loading model args from:", args_path)
with fs.open(args_path, "r") as f:
    model_args = OmegaConf.load(f)

# Device setup
gpu_number = args.gpu_number
if torch.cuda.is_available() and gpu_number >= 0:
    gpu_number = min(gpu_number, torch.cuda.device_count()-1)
    device = torch.device(f"cuda:{gpu_number}")
    print(f"Using {device} for inference.")
else:
    device = torch.device("cpu")
    print("Using CPU for inference.")

###############################################
# Build model
###############################################
model = GRUDecoder(
    neural_dim   = model_args['model']['n_input_features'],
    n_units      = model_args['model']['n_units'],
    n_days       = len(model_args['dataset']['sessions']),
    n_classes    = model_args['dataset']['n_classes'],   # diphone class count = 1600 + 1(blank)
    rnn_dropout  = model_args['model']['rnn_dropout'],
    input_dropout= model_args['model']['input_network']['input_layer_dropout'],
    n_layers     = model_args['model']['n_layers'],
    patch_size   = model_args['model']['patch_size'],
    patch_stride = model_args['model']['patch_stride'],
)

###############################################
# Load diphone checkpoint with strict=False
###############################################
ckpt_file = model_path.rstrip("/") + "/best_checkpoint"
print(f"Loading checkpoint: {ckpt_file}")

with fs.open(ckpt_file, "rb") as f:
    checkpoint = torch.load(f, map_location=device, weights_only=False)

# Clean state dict key prefixes
clean_state = {}
for k, v in checkpoint['model_state_dict'].items():
    new_k = k.replace("module.", "").replace("_orig_mod.", "")
    clean_state[new_k] = v

missing, unexpected = model.load_state_dict(clean_state, strict=False)
print("Missing keys:", missing)
print("Unexpected keys:", unexpected)

model.to(device)
model.eval()

###############################################
# Load one test session (t15.2023.08.13)
###############################################
session = "t15.2023.08.13"
session_path = os.path.join(data_dir, session)
files = fs.ls(session_path)
files = [os.path.basename(f) for f in files if f.endswith('.hdf5')]

test_data = {}
total_trials = 0

if f"data_{eval_type}.hdf5" in files:
    eval_file = os.path.join(data_dir, session, f"data_{eval_type}.hdf5")
    with fs.open(eval_file, "rb") as f:
        data = load_h5py_file(f, b2txt_csv_df)
    test_data[session] = data
    total_trials += len(data["neural_features"])
    print(f"Loaded {len(data['neural_features'])} {eval_type} trials for session {session}.")

print(f"Total {eval_type} trials: {total_trials}")
print()

###############################################
# Run diphone model inference
###############################################
with tqdm(total=total_trials, desc="Running diphone model", unit="trial") as pbar:
    for session, d in test_data.items():
        d['mono_strs'] = []
        d['diphone_logits'] = []

        input_layer = model_args['dataset']['sessions'].index(session)

        for i in range(len(d["neural_features"])):

            neural_input = d["neural_features"][i]
            neural_input = np.expand_dims(neural_input, axis=0)
            neural_input = torch.tensor(neural_input, device=device, dtype=torch.bfloat16)

            # diphone logits
            logits = runSingleDecodingStep(neural_input, input_layer, model, model_args, device)
            d['diphone_logits'].append(logits)

            # decode diphone → monophone strings
            # mono_strs = decode_diphone_logits_to_monophones(logits[0])
            # d['mono_strs'].append(mono_strs)
            mono_strs = decode_diphone_logits_to_monophones(logits[0])

            # --- PATCH: drop leading 'AA' if present ---
            if len(mono_strs) > 0 and mono_strs[0] == 'AA':
                mono_strs = mono_strs[1:]
            # --------------------------------------------        
            d['mono_strs'].append(mono_strs)

            pbar.update(1)
pbar.close()

###############################################
# Print monophone predictions
###############################################
for session, d in test_data.items():
    for i in range(len(d['mono_strs'])):

        block = d['block_num'][i]
        trial = d['trial_num'][i]

        print(f"Session: {session}, Block: {block}, Trial: {trial}")

        if eval_type == "val":
            true_seq = [MONO_LABELS[p] for p in d['seq_class_ids'][i] if p != 0]
            print("True monophones:     ", " ".join(true_seq))

        print("Pred monophones:     ", " ".join(d['mono_strs'][i]))
        print()

###############################################
# Language model inference
###############################################
r = redis.Redis(host='localhost', port=6379, db=0)
r.flushall()

remote_lm_input_stream = 'remote_lm_input'
remote_lm_output_partial_stream = 'remote_lm_output_partial'
remote_lm_output_final_stream   = 'remote_lm_output_final'

remote_lm_output_partial_last = get_current_redis_time_ms(r)
remote_lm_output_final_last   = get_current_redis_time_ms(r)
remote_lm_done_reset_last     = get_current_redis_time_ms(r)

lm_results = {
    'session': [],
    'block': [],
    'trial': [],
    'pred_sentence': [],
}

with tqdm(total=total_trials, desc="Running LM", unit="trial") as pbar:
    for session, d in test_data.items():
        for i in range(len(d['mono_strs'])):

            # Convert monophone strings → integer IDs for LM
            # convert using shared dictionary
            # mono_ids = [MONO_LABELS.index(m) for m in d['mono_strs'][i]]
            # --- FIX: flatten monophones and remove illegal tokens ---
            flat_monos = []
            for m in d['mono_strs'][i]:
                if m == ' | ':
                    continue
                # split grouped strings like 'G EH T'
                parts = m.split()
                flat_monos.extend(parts)
            
            # convert to LM IDs
            mono_ids = []
            for m in flat_monos:
                if m in MONO_LABELS:
                    mono_ids.append(MONO_LABELS.index(m))
            # -----------------------------------------------------------


            # Reset LM
            remote_lm_done_reset_last = reset_remote_language_model(r, remote_lm_done_reset_last)

            # Send logits vector (actually "phoneme sequence") to LM
            # For LM we simulate CTC sequence by sending 1-hot style logits
            fake_logits = np.zeros((len(mono_ids), len(MONO_LABELS)), dtype=np.float32)
            for t, p in enumerate(mono_ids):
                fake_logits[t][p] = 10.0  # high confidence

            remote_lm_output_partial_last, _ = send_logits_to_remote_lm(
                r,
                remote_lm_input_stream,
                remote_lm_output_partial_stream,
                remote_lm_output_partial_last,
                fake_logits,
            )

            # finalize LM
            remote_lm_output_final_last, lm_out = finalize_remote_lm(
                r,
                remote_lm_output_final_stream,
                remote_lm_output_final_last,
            )

            best_sentence = lm_out['candidate_sentences'][0]

            lm_results['session'].append(session)
            lm_results['block'].append(d['block_num'][i])
            lm_results['trial'].append(d['trial_num'][i])
            lm_results['pred_sentence'].append(best_sentence)

            pbar.update(1)
pbar.close()

###############################################
# Save predicted sentences
###############################################
output_file = os.path.join(
    model_path, f"rnn_diphone_{eval_type}_pred_{time.strftime('%Y%m%d_%H%M%S')}.csv"
)
df_out = pd.DataFrame({
    'session': lm_results['session'],
    'block': lm_results['block'],
    'trial': lm_results['trial'],
    'pred_sentence': lm_results['pred_sentence']
})
df_out.to_csv(output_file, index=False)

print("Saved predictions to:", output_file)

