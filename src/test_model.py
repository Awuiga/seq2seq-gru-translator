from model import Encoder
from torch.utils.data import DataLoader
from data import english_vocab_list
from dataset import TranslationDataset, collate_fn
from data import train_data, english_stoi, russian_stoi

encoder = Encoder(vocab_size = len(english_vocab_list),
                embedding_dim = 128, hidden_size =  256)

train_dataset = TranslationDataset(train_data, english_stoi, russian_stoi)
train_dataloader = DataLoader(
    dataset = train_dataset,
    batch_size = 32,
    shuffle = True,
    collate_fn = collate_fn
)

encoder_input_ids, decoder_input_ids, target_ids = next(iter(train_dataloader))
hidden = encoder(encoder_input_ids)
print(hidden.shape)
