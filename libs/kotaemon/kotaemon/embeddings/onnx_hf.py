from __future__ import annotations

from typing import TYPE_CHECKING

from kotaemon.base import Document, DocumentWithEmbedding, Param

from .base import BaseEmbeddings

if TYPE_CHECKING:
    import numpy as np


class OnnxHFEmbeddings(BaseEmbeddings):
    """Embeddings from a Hugging Face ONNX export, run locally via onnxruntime.

    Neither torch nor sentence-transformers is required: the model weights
    are read as ONNX and the tokenizer via the `tokenizers` library. Designed
    for ONNX exports such as `onnx-community/harrier-oss-v1-270m-ONNX`
    (Microsoft Harrier OSS v1, 270M parameters, multilingual, dim 640).

    Requirements: `pip install onnxruntime tokenizers huggingface_hub numpy`
    """

    model_name: str = Param(
        "onnx-community/harrier-oss-v1-270m-ONNX",
        help=(
            "Hugging Face repository containing an `onnx/` folder (the "
            "exported model) and a `tokenizer.json`."
        ),
        required=True,
    )
    onnx_file: str = Param(
        "onnx/model_fp16.onnx",
        help=(
            "ONNX file to load inside the repository. Common variants: "
            "`onnx/model.onnx` (fp32), `onnx/model_fp16.onnx` (fp16), "
            "`onnx/model_q4f16.onnx` (4-bit, smallest) and "
            "`onnx/model_quantized.onnx` (int8)."
        ),
    )
    pooling: str = Param(
        "lasttoken",
        help=(
            "Pooling over the token hidden states: 'lasttoken' "
            "(Gemma/Qwen embedding style) or 'mean'."
        ),
    )
    normalize: bool = Param(True, help="L2-normalize the embeddings")
    max_length: int = Param(
        2048,
        help="Maximum sequence length (tokens); longer inputs are truncated",
    )
    batch_size: int = Param(
        16, help="Batch size for embeddings: higher is faster, uses more memory"
    )

    @Param.auto()
    def client_(self):
        try:
            import onnxruntime as ort
            from huggingface_hub import snapshot_download
            from tokenizers import Tokenizer
        except ImportError as e:
            raise ImportError(
                "OnnxHFEmbeddings requires onnxruntime, tokenizers and "
                f"huggingface_hub ({e})"
            ) from e

        local_path = snapshot_download(
            repo_id=self.model_name,
            allow_patterns=[
                "onnx/*",
                "tokenizer.json",
                "tokenizer_config.json",
                "config.json",
            ],
        )

        tokenizer = Tokenizer.from_file(f"{local_path}/tokenizer.json")
        # Gemma tokenizers use <pad> (id 0); fall back to 0 for other repos.
        pad_id = tokenizer.token_to_id("<pad>")
        if pad_id is None:
            pad_id = 0
        tokenizer.enable_padding(pad_id=pad_id)
        tokenizer.enable_truncation(max_length=self.max_length)

        session = ort.InferenceSession(
            f"{local_path}/{self.onnx_file}",
            providers=["CPUExecutionProvider"],
        )
        input_names = [i.name for i in session.get_inputs()]
        if "input_ids" not in input_names:
            raise ValueError(
                f"Unexpected ONNX inputs {input_names} in "
                f"{self.model_name}/{self.onnx_file}"
            )
        return {
            "tokenizer": tokenizer,
            "session": session,
            "input_names": input_names,
        }

    def _pool(self, hidden: "np.ndarray", mask: "np.ndarray") -> "np.ndarray":
        import numpy as np

        if self.pooling == "lasttoken":
            # index of the last non-padding token of each row
            last = mask.sum(axis=1) - 1
            pooled = hidden[np.arange(hidden.shape[0]), last]
        else:  # mean pooling over real tokens
            m = mask[:, :, None]
            pooled = (hidden * m).sum(axis=1) / m.sum(axis=1)
        if self.normalize:
            pooled = pooled / np.maximum(
                np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12
            )
        return pooled

    def invoke(
        self, text: str | list[str] | Document | list[Document], *args, **kwargs
    ) -> list[DocumentWithEmbedding]:
        import numpy as np

        client = self.client_
        session = client["session"]
        tokenizer = client["tokenizer"]
        input_names = client["input_names"]

        input_ = self.prepare_input(text)
        contents = [doc.content for doc in input_]
        outputs: list[DocumentWithEmbedding] = []

        for start in range(0, len(contents), self.batch_size):
            batch = contents[start : start + self.batch_size]
            encodings = tokenizer.encode_batch(batch, add_special_tokens=True)
            ids = np.array([e.ids for e in encodings], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

            feed = {"input_ids": ids, "attention_mask": mask}
            if "position_ids" in input_names:
                feed["position_ids"] = np.tile(
                    np.arange(ids.shape[1], dtype=np.int64), (ids.shape[0], 1)
                )
            hidden = np.asarray(session.run(None, feed)[0])
            pooled = self._pool(hidden, mask)
            outputs.extend(
                DocumentWithEmbedding(content=content, embedding=row.tolist())
                for content, row in zip(batch, pooled)
            )
        return outputs

    async def ainvoke(
        self, text: str | list[str] | Document | list[Document], *args, **kwargs
    ) -> list[DocumentWithEmbedding]:
        """onnxruntime does not provide an async API."""
        return self.invoke(text, *args, **kwargs)
