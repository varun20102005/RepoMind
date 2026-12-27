import pytest
from backend import nli, grounding

YES = {"entailment":.96, "contradiction":.02, "neutral":.02}
NO = {"entailment":.02, "contradiction":.96, "neutral":.02}


def test_labels_and_threshold():
    assert nli.labels({0:"Neutral",1:"ENTAILMENT",2:"contradiction"})[1]=="entailment"
    with pytest.raises(ValueError):
        nli.labels({0:"label_0",1:"label_1",2:"label_2"})
    assert nli.verdict(dict.fromkeys(YES,1/3))=="neutral"


def test_conflicting_citations(monkeypatch):
    monkeypatch.setenv("REPOMIND_NLI_MODEL","fixture")
    def predict(folder, pairs):
        assert pairs == [("uses Redis","Redis"), ("no Redis","Redis")]
        return [YES, NO]
    monkeypatch.setattr(nli, "predict",predict)
    result=grounding.evaluate("Redis [1] [2]",[{"content":"uses Redis"},{"content":"no Redis"}])
    assert result["matched"]==1 and result["needs_review"]
    assert result["claims"][0]["semantic"]=="contradiction"


def test_unavailable_and_uncited(monkeypatch):
    monkeypatch.setenv("REPOMIND_NLI_MODEL","fixture")
    def fail(*_):
        raise OSError()
    monkeypatch.setattr(nli,"predict",fail)
    assert grounding.evaluate("No citation",[])["nli"]=="skipped"
    result=grounding.evaluate("Redis [1]",[{"content":"Redis"}])
    assert result["nli"]=="unavailable" and result["needs_review"]


def test_budget_and_lexical_conflict(monkeypatch):
    monkeypatch.setenv("REPOMIND_NLI_MODEL","fixture")
    monkeypatch.setattr(nli,"predict",lambda _,pairs:[YES]*len(pairs))
    result=grounding.evaluate("Timeout 15 [1].\n"*17,[{"content":"Timeout 10"}])
    assert result["needs_review"] and result["claims"][0]["result"]=="number"
    assert result["claims"][-1]["semantic"]=="limit"


def test_local_transformer_round_trip(tmp_path):
    # Random weights test the actual tokenizer, safetensors, label mapping and CPU path only.
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
    vocab = ["[PAD]","[UNK]","[CLS]","[SEP]","[MASK]","uses","redis"]
    (tmp_path/"vocab.txt").write_text("\n".join(vocab))
    BertTokenizer(vocab_file=str(tmp_path/"vocab.txt"),vocab={word:i for i,word in enumerate(vocab)}).save_pretrained(tmp_path)
    config=BertConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1,
                      intermediate_size=32,num_attention_heads=2,max_position_embeddings=64,
                      id2label={0:"neutral",1:"contradiction",2:"entailment"})
    BertForSequenceClassification(config).save_pretrained(tmp_path)
    scores=nli.predict(str(tmp_path),[("uses redis","redis")])[0]
    assert set(scores)==nli.LABELS and sum(scores.values())==pytest.approx(1)
    assert nli.predict(str(tmp_path),[("uses redis "*50, "redis")]) == [None]
    nli.load.cache_clear()
