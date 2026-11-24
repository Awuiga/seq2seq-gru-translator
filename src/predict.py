import torch
from data import config, train_data
import re

from data import (
    english_vocab_list,
    russian_vocab_list,
    english_stoi,
    russian_stoi,
    russian_itos,
    encode
)

from model import Encoder, Decoder, Seq2Seq


embedding_dim = config['embedding_dim']
hidden_size = config['hidden_size']

device = 'cuda' if torch.cuda.is_available() else 'cpu'

checkpoint_path = f'model_{len(train_data)}.pt'

encoder = Encoder(len(english_vocab_list), embedding_dim, hidden_size)
decoder = Decoder(len(russian_vocab_list), embedding_dim, hidden_size)
seq2seq = Seq2Seq(encoder, decoder)

model = seq2seq.to(device)

state_dict = torch.load(
    checkpoint_path ,
    map_location = device,
    weights_only = True
)
model.load_state_dict(state_dict)

model.eval()

def translate(text):
    encoder_input_ids = encode(text, english_stoi)
    encoder_input_ids = torch.tensor(encoder_input_ids, dtype = torch.long)
    encoder_input_ids = encoder_input_ids.unsqueeze(0)
    encoder_input_ids = encoder_input_ids.to(device)
    with torch.no_grad():
        hidden = model.encoder(encoder_input_ids)
        decoder_input_ids = [[russian_stoi["<SOS>"]]]
        decoder_input_ids = torch.tensor(decoder_input_ids, dtype = torch.long)
        decoder_input_ids = decoder_input_ids.to(device)
        generated_ids = []
        max_length = 30

        for step in range(max_length):
            logits, hidden = model.decoder(decoder_input_ids, hidden)
            predicted_id = logits.argmax(dim = -1)
            if predicted_id.item() == russian_stoi["<EOS>"]:
                break
            generated_ids.append(predicted_id.item())
            decoder_input_ids = predicted_id

    generated_tokens = []
    for ids in generated_ids:
        generated_tokens.append(russian_itos[ids])
    text =  ' '.join(generated_tokens)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return text


if __name__ == "__main__":
    print(translate("Hello my friend"))
    print(translate("I love you"))
    print(translate("How are you?"))
    print(translate("I want to go home"))
    print(translate("The weather is beautiful today"))
    print(translate("I am learning deep learning"))
    print(translate("My brother bought a new car yesterday"))
    print(translate("I don't know what you are talking about"))
