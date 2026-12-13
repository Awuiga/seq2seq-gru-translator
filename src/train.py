import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from data import val_data
from data import config
import time
import pandas as pd

from data import (
    train_data,
    english_stoi,
    russian_stoi,
    english_vocab_list,
    russian_vocab_list
)

from dataset import TranslationDataset, collate_fn
from model import Encoder, Decoder, Seq2Seq

batch_size = config["batch_size"]
embedding_dim = config['embedding_dim']
hidden_size = config['hidden_size']
learning_rate = config['learning_rate']
epochs = config['epochs']
seed = config['seed']

torch.manual_seed(seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

train_dataset = TranslationDataset(train_data, english_stoi, russian_stoi)

train_dataloader = DataLoader(

    dataset = train_dataset,
    batch_size = batch_size,
    shuffle = True,
    collate_fn = collate_fn
)

encoder = Encoder(len(english_vocab_list), embedding_dim, hidden_size)
decoder = Decoder(len(russian_vocab_list), embedding_dim, hidden_size)
seq2seq = Seq2Seq(encoder, decoder)

model = seq2seq.to(device)

criterion = nn.CrossEntropyLoss(ignore_index = 0)
optimizer = torch.optim.AdamW(model.parameters(), lr = learning_rate)

best_val_loss = float('inf')

val_dataset = TranslationDataset(val_data, english_stoi, russian_stoi)

val_dataloader = DataLoader(
    dataset = val_dataset,
    batch_size = batch_size,
    shuffle = False,
    collate_fn = collate_fn
)

checkpoint_path = f'model_{len(train_dataset)}.pt'
start_time = time.perf_counter()
epoch_history = []
train_loss_history = []
val_loss_history = []

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for encoder_input_ids, decoder_input_ids, target_ids in train_dataloader:
        optimizer.zero_grad()
        encoder_input_ids = encoder_input_ids.to(device)
        decoder_input_ids = decoder_input_ids.to(device)
        target_ids = target_ids.to(device)
        logits = model(encoder_input_ids, decoder_input_ids)
        logits = logits.reshape(-1, len(russian_vocab_list))
        target_ids = target_ids.reshape(-1)
        loss = criterion(logits, target_ids)
        total_loss += loss.item()
        loss.backward()
        optimizer.step()
    avg_loss = total_loss / len(train_dataloader)

    model.eval()
    with torch.no_grad():
        val_total_loss = 0
        for val_encoder_input_ids, val_decoder_input_ids, val_target_ids in val_dataloader:
            val_encoder_input_ids = val_encoder_input_ids.to(device)
            val_decoder_input_ids = val_decoder_input_ids.to(device)
            val_target_ids = val_target_ids.to(device)
            logits = model(val_encoder_input_ids, val_decoder_input_ids)
            logits = logits.reshape(-1, len(russian_vocab_list))
            val_target_ids = val_target_ids.reshape(-1)
            val_loss = criterion(logits, val_target_ids)
            val_total_loss += val_loss.item()
        avg_val_loss = val_total_loss / len(val_dataloader)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), checkpoint_path )
        print(f"Epoch {epoch + 1}/{epochs} | Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Best: {best_val_loss:.4f}")
    epoch_history.append(epoch + 1)
    train_loss_history.append(avg_loss)
    val_loss_history.append(avg_val_loss)
training_time = time.perf_counter() - start_time
history = pd.DataFrame({
    'epoch': epoch_history,
    'train_loss': train_loss_history,
    'val_loss': val_loss_history
})
history_path = f'history_{len(train_dataset)}.csv'
history.to_csv(history_path, index=False)
print(f"Training time: {training_time:.2f} seconds")
print(f"Training time: {training_time / 60:.2f} minutes") 
