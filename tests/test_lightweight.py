from tokenizers import Tokenizer, models, pre_tokenizers

from backend.tokenization import LocalTokenizer


def test_local_offsets_ignore_exported_limits(tmp_path):
    raw = Tokenizer(models.WordLevel({"[PAD]":0, "hello":1, "[UNK]":2}, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.enable_truncation(max_length=2)
    raw.enable_padding(length=2)
    raw.save(str(tmp_path/"tokenizer.json"))
    local = LocalTokenizer(tmp_path/"tokenizer.json")
    assert local.encode("hello") == [1]
    result = local("hello hello hello", return_offsets_mapping=True)
    assert result["input_ids"] == [1, 1, 1]
    assert result["offset_mapping"][-1] == (12,17)
