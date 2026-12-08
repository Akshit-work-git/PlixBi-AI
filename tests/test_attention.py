import torch
from model.transformer import ModelConfig, Transformer, KVCache


def tiny_model():
    torch.manual_seed(1)
    return Transformer(ModelConfig(vocab_size=128, dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
                                   hidden_dim=128, max_seq_len=32)).eval()


def test_shapes_and_no_biases():
    model = tiny_model()
    x = torch.randint(0, 128, (2, 9))
    logits, loss = model(x, labels=x)
    assert logits.shape == (2, 9, 128) and loss.ndim == 0
    assert all(not name.endswith("bias") for name, _ in model.named_parameters())


def test_kv_cache_matches_full_decode():
    model = tiny_model()
    x = torch.randint(0, 128, (1, 8))
    with torch.no_grad():
        full, _ = model(x)
        cache = KVCache(2)
        pieces = [model(x[:, i:i+1], cache=cache)[0] for i in range(x.size(1))]
    cached = torch.cat(pieces, dim=1)
    torch.testing.assert_close(full, cached, atol=2e-5, rtol=2e-5)
