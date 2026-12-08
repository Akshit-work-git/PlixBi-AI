from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from tokenizer import ChatTokenizer
from tokenizer.tokenizer import SPECIAL_TOKENS


def test_round_trip(tmp_path):
    tok = Tokenizer(models.BPE(unk_token="<|unk|>")); tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(["hello world", "A café and some code: x += 1"] * 20,
                            trainers.BpeTrainer(vocab_size=100, special_tokens=SPECIAL_TOKENS + ["<|unk|>"]))
    path = tmp_path / "tokenizer.json"; tok.save(str(path)); wrapped = ChatTokenizer(path)
    text = "hello café"
    assert wrapped.decode(wrapped.encode(text)) == text
