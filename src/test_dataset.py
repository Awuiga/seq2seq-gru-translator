from data import train_data, english_stoi, russian_stoi
from torch.utils.data import DataLoader
from dataset import TranslationDataset, collate_fn
from data import english_vocab_list, russian_vocab_list
from model import Encoder, Decoder
from model import Seq2Seq
import torch
import torch.nn as nn

train_dataset = TranslationDataset(train_data, english_stoi, russian_stoi)

train_loader = DataLoader(
    dataset = train_dataset,
    batch_size = 32,
    shuffle = True,
    collate_fn = collate_fn
)

encoder_input_ids, decoder_input_ids, target_ids = next(iter(train_loader))

encoder = Encoder(len(english_vocab_list), 128, 256)
decoder = Decoder(len(russian_vocab_list), 128, 256)
hidden = encoder(encoder_input_ids)
logits, hidden = decoder(decoder_input_ids, hidden)

model = Seq2Seq(encoder, decoder)
logits = model(encoder_input_ids, decoder_input_ids)

criterion = nn.CrossEntropyLoss(ignore_index = 0)
logits = logits.reshape(-1, len(russian_vocab_list))
target_ids = target_ids.reshape(-1)
loss = criterion(logits, target_ids)
print(loss.item())
