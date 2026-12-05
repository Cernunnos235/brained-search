"""Tests des libellés « vendor » des tableaux de Resources.

La colonne ``vendor`` doit indiquer le fournisseur réel du modèle, pas la
classe d'implémentation : les LLM du pool partagent tous ``ChatOpenAI`` mais
appellent OpenRouter ou LLM Gateway, et l'embedding Nemotron d'OpenRouter est
un modèle Nvidia.
"""

from ktem.utils.vendor_label import llm_vendor, model_vendor

LLMGATEWAY_LLM = {
    "__type__": "kotaemon.llms.ChatOpenAI",
    "base_url": "https://api.llmgateway.io/v1",
    "model": "glm-5.3-flash",
    "api_key": "llmgtwy_x",
}
OPENROUTER_LLM = {
    "__type__": "kotaemon.llms.ChatOpenAI",
    "base_url": "https://openrouter.ai/api/v1",
    "model": "particle-ai/particle-1:free",
    "api_key": "sk-or-x",
}
OPENROUTER_NEMOTRON_EMBEDDING = {
    "__type__": "kotaemon.embeddings.OpenAIEmbeddings",
    "base_url": "https://openrouter.ai/api/v1",
    "model": "nvidia/nemotron-3.5-embed-1b:free",
    "api_key": "sk-or-x",
}
LLMGATEWAY_OPENAI_EMBEDDING = {
    "__type__": "kotaemon.embeddings.OpenAIEmbeddings",
    "base_url": "https://api.llmgateway.io/v1",
    "model": "text-embedding-3-small",
    "api_key": "llmgtwy_x",
}
FASTEMBED_BAAI_EMBEDDING = {
    "__type__": "kotaemon.embeddings.FastEmbedEmbeddings",
    "model_name": "BAAI/bge-base-en-v1.5",
}
ONNX_HF_EMBEDDING = {
    "__type__": "kotaemon.embeddings.OnnxHFEmbeddings",
    "model_name": "onnx-community/harrier-oss-v1-270m-ONNX",
}
OPENROUTER_NEMOTRON_RERANKING = {
    "__type__": "kotaemon.rerankings.CohereReranking",
    "model_name": "nvidia/nemotron-3.5-rerank-8b:free",
    "base_url": "https://openrouter.ai/api",
}


def test_llm_vendor_names_the_api_provider():
    assert llm_vendor(LLMGATEWAY_LLM) == "llmgateway"
    assert llm_vendor(OPENROUTER_LLM) == "openrouter"


def test_llm_vendor_falls_back_to_the_class_without_base_url():
    spec = {"__type__": "kotaemon.llms.chats.langchain_based.LCGeminiChat"}
    assert llm_vendor(spec) == "LCGeminiChat"


def test_model_vendor_names_the_model_maker():
    assert model_vendor(OPENROUTER_NEMOTRON_EMBEDDING, "embedding") == "Nvidia"
    assert model_vendor(FASTEMBED_BAAI_EMBEDDING, "embedding") == "BAAI"
    assert model_vendor(OPENROUTER_NEMOTRON_RERANKING, "reranking") == "Nvidia"


def test_model_vendor_drops_the_resource_suffix_of_the_class():
    # l'embedding OpenAI passe par LLM Gateway : le vendor reste l'éditeur du
    # modèle, pas le fournisseur d'API (contrairement aux LLM)
    assert model_vendor(LLMGATEWAY_OPENAI_EMBEDDING, "embedding") == "OpenAI"
    assert model_vendor(ONNX_HF_EMBEDDING, "embedding") == "OnnxHF"


def test_model_vendor_keeps_a_class_that_is_only_the_suffix():
    spec = {"__type__": "kotaemon.embeddings.Embeddings"}
    assert model_vendor(spec, "embedding") == "Embeddings"


def test_vendor_of_an_entry_without_type():
    assert llm_vendor({}) == "-"
    assert model_vendor({}, "embedding") == "-"
