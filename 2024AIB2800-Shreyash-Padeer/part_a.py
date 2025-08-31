import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
import re
import string
from collections import Counter
import os

SEED = 42

torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ==============================================================
MAX_LEN = 200
VOCAB_SIZE = 30000
EMBEDDING_DIM = 256
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.004

TRAIN_FILE = 'Datasets/TrainData.csv'
TEST_FILE = 'Datasets/TestLabels.csv'

Column_Names = ['Text', 'Category']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


if not os.path.exists(TRAIN_FILE):
    print(f"ERROR: Training file not found at {TRAIN_FILE}")
    raise FileNotFoundError(f"Training file not found: {TRAIN_FILE}")
if not os.path.exists(TEST_FILE):
     print(f"ERROR: Testing file not found at {TEST_FILE}")
     raise FileNotFoundError(f"Testing file not found: {TEST_FILE}")


train_df = pd.read_csv(TRAIN_FILE, usecols=[0,1], header=0, encoding='utf-8')
test_df = pd.read_csv(TEST_FILE, usecols=[1,2], header=0, encoding='utf-8')

train_df.columns = Column_Names
test_df.columns = Column_Names

def clean_text(text):
    text = text.lower()
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

train_df['Clean_Text'] = train_df['Text'].apply(clean_text)
test_df['Clean_Text'] = test_df['Text'].apply(clean_text)

label_encoder = LabelEncoder()
train_df['Category_ID'] = label_encoder.fit_transform(train_df['Category'])
test_df['Category_ID'] = label_encoder.transform(test_df['Category'])

num_classes = len(label_encoder.classes_)

word_counts = Counter()
for text in train_df['Clean_Text']:
    word_counts.update(text.split())

vocab = {word: i+2 for i, (word, count) in enumerate(word_counts.most_common(VOCAB_SIZE - 2))}
vocab['<PAD>'] = 0
vocab['<OOV>'] = 1
actual_vocab_size = len(vocab)
print(f"Actual vocabulary size: {actual_vocab_size} (max was {VOCAB_SIZE})")


def tokenize_and_pad(text, vocab, max_len):
    tokens = text.split()
    sequence = [vocab.get(word, vocab['<OOV>']) for word in tokens]
    padded_sequence = sequence[:max_len] + [vocab['<PAD>']] * max(0, max_len - len(sequence))
    return padded_sequence

train_sequences = [tokenize_and_pad(text, vocab, MAX_LEN) for text in train_df['Clean_Text']]
test_sequences = [tokenize_and_pad(text, vocab, MAX_LEN) for text in test_df['Clean_Text']]

y_train = train_df['Category_ID'].values
y_test = test_df['Category_ID'].values

class TextDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]

train_dataset = TextDataset(train_sequences, y_train)
test_dataset = TextDataset(test_sequences, y_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ===================================================

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for sequences, labels in dataloader:
        sequences, labels = sequences.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(sequences)
        loss = criterion(outputs, labels)
        loss.backward()
        # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for sequences, labels in dataloader:
            sequences, labels = sequences.to(device), labels.to(device)
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    all_labels_np = np.array(all_labels)
    all_preds_np = np.array(all_preds)
    micro_f1 = f1_score(all_labels_np, all_preds_np, average='micro', zero_division=0)
    accuracy = np.mean(all_preds_np == all_labels_np) if len(all_labels_np) > 0 else 0

    print(f"Test Loss: {avg_loss:.4f}, Test Acc: {accuracy:.4f}, Test Micro F1: {micro_f1:.4f}")
    return avg_loss, micro_f1, accuracy

def run_training(model, model_name, train_loader, test_loader, criterion, optimizer, device, epochs=EPOCHS):
    print(f"\n--- Training Model: {model_name} ---")
    train_losses = []
    test_losses = []
    test_f1_scores = []
    best_test_f1 = -1.0
    best_epoch = -1

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_f1, test_acc = evaluate(model, test_loader, criterion, device)

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        test_f1_scores.append(test_f1)

        print(f"Epoch {epoch+1} Summary => Train Loss: {train_loss:.4f}") # Test metrics printed in evaluate()

        if test_f1 > best_test_f1:
             best_test_f1 = test_f1
             best_epoch = epoch + 1
             print(f"*** Yay! new best Test Micro F1 found: {best_test_f1:.4f} at epoch {best_epoch} ***")

    print(f"\n--- Training Complete for {model_name} ---")
    print(f"Best Micro F1 on Test Set during training: {best_test_f1:.4f} (achieved at epoch {best_epoch})")

    return best_test_f1

# ================================================================

class CnnLstmClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes,
                 n_filters, filter_size, dropout_rate, use_attention=False, padding_idx=0, num_lstm_layers=1):
        super().__init__()
        self.use_attention = use_attention
        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.conv1d = nn.Conv1d(in_channels=embed_dim, out_channels=n_filters, kernel_size=filter_size, padding='same')
        self.relu = nn.ReLU()

        lstm_dropout = dropout_rate if num_lstm_layers > 1 else 0
        self.lstm = nn.LSTM(n_filters, hidden_dim, num_layers=num_lstm_layers,
                            bidirectional=True, batch_first=True, dropout=lstm_dropout)

        lstm_output_dim = hidden_dim * 2

        if self.use_attention:
            self.attention_W = nn.Linear(lstm_output_dim, lstm_output_dim, bias=False)
            self.attention_u = nn.Linear(lstm_output_dim, 1, bias=False)

        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(lstm_output_dim, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, text):
        embedded = self.dropout(self.embedding(text)) 
        embedded_permuted = embedded.permute(0, 2, 1)
        conved = self.relu(self.conv1d(embedded_permuted))
        conved_permuted = conved.permute(0, 2, 1)
        lstm_output, (hidden, cell) = self.lstm(conved_permuted)

        if self.use_attention:
            uit = torch.tanh(self.attention_W(lstm_output))
            ait = self.attention_u(uit).squeeze(2)
            alpha = torch.softmax(ait, dim=1).unsqueeze(1)
            context_vector = torch.bmm(alpha, lstm_output).squeeze(1)
            final_features = self.dropout(context_vector)
        else:
             hidden_fwd = hidden[-2, :, :]
             hidden_bwd = hidden[-1, :, :]
             final_features = torch.cat((hidden_fwd, hidden_bwd), dim=1)
             final_features = self.dropout(final_features)

        fc1_out = self.relu(self.fc1(final_features))
        fc1_out = self.dropout(fc1_out)
        logits = self.fc2(fc1_out)
        return logits

# ===============================================================================


HIDDEN_DIM_LSTM = 64
N_FILTERS = 64
FILTER_SIZE = 3
DROPOUT_RATE_CNN_LSTM = 0.5
NUM_LSTM_LAYERS = 2

cnn_lstm_results = {}

# model_name_no_att = "CNN-LSTM (Without Attention)"
# cnn_lstm_model_pt = CnnLstmClassifier(
#     vocab_size=actual_vocab_size,
#     embed_dim=EMBEDDING_DIM,
#     hidden_dim=HIDDEN_DIM_LSTM,
#     num_classes=num_classes,
#     n_filters=N_FILTERS,
#     filter_size=FILTER_SIZE,
#     dropout_rate=DROPOUT_RATE_CNN_LSTM,
#     use_attention=False,
#     num_lstm_layers=NUM_LSTM_LAYERS,
#     padding_idx=vocab['<PAD>']
# ).to(device)

# criterion_cnn_lstm = nn.CrossEntropyLoss()
# optimizer_cnn_lstm = optim.Adam(cnn_lstm_model_pt.parameters(), lr=LEARNING_RATE)

# best_f1_no_att = run_training(
#     cnn_lstm_model_pt,
#     model_name_no_att,
#     train_loader,
#     test_loader,
#     criterion_cnn_lstm,
#     optimizer_cnn_lstm,
#     device,
#     epochs=EPOCHS
# )
# cnn_lstm_results[model_name_no_att] = best_f1_no_att


model_name_att = "CNN-LSTM (With Attention)"
cnn_lstm_attention_model_pt = CnnLstmClassifier(
    vocab_size=actual_vocab_size,
    embed_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM_LSTM,
    num_classes=num_classes,
    n_filters=N_FILTERS,
    filter_size=FILTER_SIZE,
    dropout_rate=DROPOUT_RATE_CNN_LSTM,
    use_attention=True,
    num_lstm_layers=NUM_LSTM_LAYERS,
    padding_idx=vocab['<PAD>']
).to(device)

criterion_cnn_lstm_att = nn.CrossEntropyLoss()
optimizer_cnn_lstm_att = optim.Adam(cnn_lstm_attention_model_pt.parameters(), lr=LEARNING_RATE)

best_f1_att = run_training(
    cnn_lstm_attention_model_pt,
    model_name_att,
    train_loader,
    test_loader,
    criterion_cnn_lstm_att,
    optimizer_cnn_lstm_att,
    device,
    epochs=EPOCHS
)
cnn_lstm_results[model_name_att] = best_f1_att

