from transformers import PretrainedConfig


class ZuihoConfig(PretrainedConfig):
    model_type = "zuiho"

    def __init__(
        self,
        vocab_size: int = 32768,
        hidden_size: int = 1280,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 20,
        num_key_value_heads: int = 2,
        intermediate_size: int = 5120,
        max_position_embeddings: int = 1024,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        engram_dim: int = 128,
        use_supercell_int64: bool = True,
        sh4_group_size: int = 64,
        sh4_beta: float = 1.85,
        pq_subspaces: int = 16,
        pq_centroids: int = 256,
        rag_layer: int = 12,
        pkm_n_sub: int = 1024,
        pkm_d_k: int = 64,
        pkm_d_v: int = 256,
        pkm_sub_k: int = 32,
        pkm_top_k: int = 8,
        rope_theta: float = 10000.0,
        photon_kv: bool = True,
        photon_chunk_size: int = 4,
        photon_bottom_window: int = 96,
        photon_top_window: int = 128,
        photon_recent_window: int = 48,
        photon_coarse_start: int = 6,
        photon_coarse_end: int = 20,
        **kwargs,
    ):
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.engram_dim = engram_dim
        self.use_supercell_int64 = use_supercell_int64
        self.sh4_group_size = sh4_group_size
        self.sh4_beta = sh4_beta
        self.pq_subspaces = pq_subspaces
        self.pq_centroids = pq_centroids
        self.rag_layer = rag_layer
        self.pkm_n_sub = pkm_n_sub
        self.pkm_d_k = pkm_d_k
        self.pkm_d_v = pkm_d_v
        self.pkm_sub_k = pkm_sub_k
        self.pkm_top_k = pkm_top_k
        self.rope_theta = rope_theta
        self.photon_kv = photon_kv
        self.photon_chunk_size = photon_chunk_size
        self.photon_bottom_window = photon_bottom_window
        self.photon_top_window = photon_top_window
        self.photon_recent_window = photon_recent_window
        self.photon_coarse_start = photon_coarse_start
        self.photon_coarse_end = photon_coarse_end
