"""Install a pinned, quantized cross-encoder at build time. No runtime downloads."""
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
FILES = {
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "onnx/model_quint8_avx2.onnx": "c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9",
}


def folder():
    return Path(os.getenv("REPOMIND_RERANK_DIR") or Path(__file__).resolve().parents[1] / "models" / "rank")


def enabled():
    return os.getenv("REPOMIND_RERANK", "1" if folder().is_dir() else "0") == "1"


def install():
    download(folder(), MODEL, REVISION, FILES)


def install_embeddings(dest):
    download(dest, "sentence-transformers/all-MiniLM-L6-v2",
             "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", {
        "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        "onnx/model_quint8_avx2.onnx": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    }, rename_model=True)


def download(dest, model, revision, files, rename_model=False):
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        for remote, digest in files.items():
            file = Path(tmp) / Path(remote).name
            with urlopen(f"https://huggingface.co/{model}/resolve/{revision}/{remote}", timeout=120) as response:
                file.write_bytes(response.read(30_000_000))
            if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                raise ValueError("Invalid model download")
        for file in Path(tmp).iterdir():
            file.replace(dest / ("model.onnx" if rename_model and file.suffix == ".onnx" else file.name))


class LocalRanker:
    def __init__(self, path):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        ort.disable_telemetry_events()
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=384)
        self.tokenizer.enable_padding()
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 2
        settings.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(str(path / "model_quint8_avx2.onnx"), settings,
                                            providers=["CPUExecutionProvider"])

    def predict(self, pairs, **kwargs):
        import numpy as np
        scores = []
        for start in range(0, len(pairs), 4):
            rows = self.tokenizer.encode_batch(pairs[start:start+4])
            fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
            feeds = {i.name: np.asarray([getattr(row, fields[i.name]) for row in rows], dtype=np.int64)
                     for i in self.session.get_inputs()}
            scores.extend(self.session.run(None, feeds)[0].reshape(-1).tolist())
        return scores


if __name__ == "__main__":
    install()
