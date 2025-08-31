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
LEARNING_RATE = 1e-3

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

# --- Transformer Components ---

class PositionalEmbedding(nn.Module):
    def __init__(self, max_len, embed_dim):
        super().__init__()
        self.pos_embedding = nn.Embedding(max_len, embed_dim)
        self.register_buffer('positions', torch.arange(max_len))

    def forward(self, token_embedding):
        batch_size, seq_len = token_embedding.size(0), token_embedding.size(1)
        positions_seq = self.positions[:seq_len].unsqueeze(0).expand(batch_size, -1).to(token_embedding.device) # Shape: (batch_size, seq_len)
        pos_embeds = self.pos_embedding(positions_seq)
        return token_embedding + pos_embeds

class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout_rate):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout_rate, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(ff_dim, embed_dim)
        )
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x, mask=None):
        attn_output, _ = self.attention(x, x, x, key_padding_mask=mask)

        x = self.norm1(x + self.dropout(attn_output))

        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x

class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, max_len, num_heads, ff_dim,
                 num_encoder_blocks, num_classes, use_positional_embedding=True,
                 dropout_rate=0.1, padding_idx=0):
        super().__init__()
        self.use_positional_embedding = use_positional_embedding
        self.padding_idx = padding_idx

        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        if self.use_positional_embedding:
            self.pos_embedding = PositionalEmbedding(max_len, embed_dim)

        self.encoder_blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, ff_dim, dropout_rate)
            for _ in range(num_encoder_blocks)
        ])

        self.dropout_emb = nn.Dropout(dropout_rate)
        self.dropout_fc = nn.Dropout(0.3)
        self.fc1 = nn.Linear(embed_dim, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, num_classes)

    def _create_padding_mask(self, sequences):
        return (sequences == self.padding_idx)

    def forward(self, sequences):
        attn_mask = self._create_padding_mask(sequences).to(sequences.device) # Ensure mask is on correct device

        x = self.token_embedding(sequences)
        if self.use_positional_embedding:
            x = self.pos_embedding(x)

        x = self.dropout_emb(x)

        for block in self.encoder_blocks:
             x = block(x, mask=attn_mask)

        pool_mask = (~attn_mask).float().unsqueeze(-1)
        masked_x = x * pool_mask
        summed_x = masked_x.sum(dim=1)
        num_non_padded = pool_mask.sum(dim=1).clamp(min=1e-9)
        pooled_output = summed_x / num_non_padded

        x = self.dropout_fc(pooled_output)
        x = self.relu(self.fc1(x))
        x = self.dropout_fc(x)
        logits = self.fc2(x)
        return logits

# ===============================================================================


transformer_results_pt = {}

NUM_HEADS = 4
FF_DIM = EMBEDDING_DIM * 2
TRANSFORMER_DROPOUT = 0.1

# encoder_block_options = [1, 2, 4]
encoder_block_options = [1, 2, 4]
best_tf_f1 = -1.0
best_tf_config = ""
best_num_blocks_tf = -1

for num_blocks in encoder_block_options:
    model_name_tf = f"Transformer ({num_blocks} Blocks, PosEmbed=True)"
    print(f"\n--- Testing {model_name_tf} ---")

    transformer_model_pt = TransformerClassifier(
        vocab_size=actual_vocab_size,
        embed_dim=EMBEDDING_DIM,
        max_len=MAX_LEN,
        num_heads=NUM_HEADS,
        ff_dim=FF_DIM,
        num_encoder_blocks=num_blocks,
        num_classes=num_classes,
        use_positional_embedding=True,
        dropout_rate=TRANSFORMER_DROPOUT,
        padding_idx=vocab['<PAD>']
    ).to(device)

    criterion_tf = nn.CrossEntropyLoss()
    optimizer_tf = optim.Adam(transformer_model_pt.parameters(), lr=LEARNING_RATE)

    f1 = run_training(
        transformer_model_pt,
        model_name_tf,
        train_loader,
        test_loader,
        criterion_tf,
        optimizer_tf,
        device,
        epochs=EPOCHS
    )
    config_key = f'Blocks_{num_blocks}_PosEmbed_True'
    transformer_results_pt[config_key] = f1
    if f1 > best_tf_f1:
        best_tf_f1 = f1
        best_tf_config = config_key
        best_num_blocks_tf = num_blocks

if best_num_blocks_tf == -1:
    best_num_blocks_tf = 2 

# model_name_no_pos = f"Transformer ({best_num_blocks_tf} Blocks, PosEmbed=False)"

# transformer_no_pos_model_pt = TransformerClassifier(
#     vocab_size=actual_vocab_size,
#     embed_dim=EMBEDDING_DIM,
#     max_len=MAX_LEN,
#     num_heads=NUM_HEADS,
#     ff_dim=FF_DIM,
#     num_encoder_blocks=best_num_blocks_tf,
#     num_classes=num_classes,
#     use_positional_embedding=False,
#     dropout_rate=TRANSFORMER_DROPOUT,
#     padding_idx=vocab['<PAD>']
# ).to(device)

# criterion_tf_no_pos = nn.CrossEntropyLoss()
# optimizer_tf_no_pos = optim.Adam(transformer_no_pos_model_pt.parameters(), lr=LEARNING_RATE)

# f1_no_pos = run_training(
#     transformer_no_pos_model_pt,
#     model_name_no_pos,
#     train_loader,
#     test_loader,
#     criterion_tf_no_pos,
#     optimizer_tf_no_pos,
#     device,
#     epochs=EPOCHS
# )
# config_key_no_pos = f'Blocks_{best_num_blocks_tf}_PosEmbed_False'
# transformer_results_pt[config_key_no_pos] = f1_no_pos


print("\n--- Transformer Experiment Results Summary ---")
for config, f1_score_val in transformer_results_pt.items():
    print(f"{config}: Best Test Micro F1 = {f1_score_val:.4f}")

