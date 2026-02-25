# coding: utf-8
from __future__ import absolute_import, division, print_function

import json  # Load concept text config
import os  # Environment variables and path handling
import torch
import torch.nn as nn
import torch.nn.functional as F


class KL_Divergence_Loss(nn.Module):
    """Standard KL divergence loss"""

    def __init__(self):
        super().__init__()
        self.kl = nn.KLDivLoss(reduction='batchmean')

    def forward(self, logits1, logits2):
        probs1 = torch.sigmoid(logits1)
        probs2 = torch.sigmoid(logits2)
        eps = 1e-8
        log_probs1 = torch.log(probs1 + eps)
        loss = self.kl(log_probs1, probs2)
        return loss


class SinkhornLoss(nn.Module):
    """Sinkhorn loss based on optimal transport"""

    def __init__(self, epsilon=0.01, n_iters=5):
        super().__init__()
        self.epsilon = epsilon
        self.n_iters = n_iters

    def forward(self, logits1, logits2):
        P = F.softmax(logits1, dim=1)
        Q = F.softmax(logits2, dim=1)
        return torch.dist(P, Q, p=2)


class Attn_Net_Gated(nn.Module):
    """Gated Attention"""

    def __init__(self, L=1024, D=256, dropout=False, n_concept=10, n_classes=1):
        super().__init__()
        attn_a = [nn.Linear(L, D), nn.Tanh()]
        attn_b = [nn.Linear(L, D), nn.Sigmoid()]
        if dropout:
            attn_a.append(nn.Dropout(0.25))
            attn_b.append(nn.Dropout(0.25))
        self.attention_a = nn.Sequential(*attn_a)
        self.attention_b = nn.Sequential(*attn_b)
        self.attention_c = nn.Linear(n_concept, n_classes)

    def forward(self, proto, x):
        if proto.dim() == 3:
            proto = proto.squeeze(0)
        a = self.attention_a(proto)
        b = self.attention_b(x)
        proto_A = torch.mm(a, b.T).T
        A_raw = self.attention_c(proto_A)
        return proto_A, A_raw


class CrossAttentionAdapter(nn.Module):
    """Transformer-based Cross Attention"""

    def __init__(self, L=512, n_concept=10, n_classes=1, temperature=1.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=L, num_heads=4, batch_first=True)
        self.attention_c = nn.Linear(n_concept, n_classes)
        self.layer_norm = nn.LayerNorm(L)
        self.temperature = temperature

    def forward(self, proto, x, key_padding_mask=None):
        if proto.dim() == 2:
            proto = proto.unsqueeze(0)
        if x.dim() == 2:
            x = x.unsqueeze(0)

        if key_padding_mask is not None:
            if key_padding_mask.dim() == 1:
                key_padding_mask = key_padding_mask.unsqueeze(0)
            assert key_padding_mask.shape[0] == x.shape[0]
            assert key_padding_mask.shape[1] == x.shape[1]

        attn_output, attn_weights = self.mha(
            query=proto, key=x, value=x,
            key_padding_mask=key_padding_mask
        )

        proto = self.layer_norm(proto + attn_output)
        concept_A = attn_weights.squeeze(0).T

        if self.temperature != 1.0:
            concept_A_logits = torch.log(concept_A + 1e-8)
            concept_A_logits = concept_A_logits / self.temperature
            concept_A = F.softmax(concept_A_logits, dim=1)

        A_raw = self.attention_c(concept_A)
        return proto, concept_A, A_raw


class MetaNet(nn.Module):
    """Generates prompt offsets from image features"""

    def __init__(self, vis_dim, ctx_dim, n_ctx):
        super().__init__()
        self.fc1 = nn.Linear(vis_dim, vis_dim // 2)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(vis_dim // 2, ctx_dim * n_ctx)
        self.n_ctx = n_ctx
        self.ctx_dim = ctx_dim

    def forward(self, img_features):
        x = self.fc1(img_features)
        x = self.relu(x)
        x = self.fc2(x)
        x = x.reshape(x.shape[0], self.n_ctx, self.ctx_dim)
        return x


class PromptLearner(nn.Module):
    """Static Prompt Learner (CONCH)"""

    def __init__(self, classnames, clip_model, prototype_number, model_type='CONCH_V1'):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = prototype_number

        from external.conch.open_clip_custom import get_tokenizer, tokenize
        ctx_dim = clip_model.text.token_embedding.weight.shape[1]
        tokenizer = get_tokenizer()

        ctx_vectors = torch.empty(n_ctx, ctx_dim)
        nn.init.normal_(ctx_vectors, std=0.02)
        self.ctx = nn.Parameter(ctx_vectors)

        prompt_prefix = " ".join(["X"] * n_ctx)
        classnames = [name.replace("_", " ") for name in classnames]
        prompts = [prompt_prefix + " " + name for name in classnames]

        tokenized_prompts = tokenize(tokenizer, prompts).to(next(clip_model.parameters()).device)
        with torch.no_grad():
            _, embedding = clip_model.encode_text(tokenized_prompts, normalize=True)

        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])
        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts

    def forward(self, img_features=None):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        prefix = self.token_prefix
        suffix = self.token_suffix
        prompts = torch.cat([prefix, ctx, suffix], dim=1)
        return prompts


class InstanceConditionedPromptLearner(PromptLearner):
    """Instance-Conditioned Dynamic Prompt Learner (CONCH)"""

    def __init__(self, classnames, clip_model, prototype_number, vis_dim=512, model_type='CONCH_V1'):
        super().__init__(classnames, clip_model, prototype_number, model_type=model_type)

        ctx_dim = clip_model.text.token_embedding.weight.shape[1]
        self.meta_net = MetaNet(vis_dim, ctx_dim, prototype_number)

    def forward(self, img_features):
        batch_size = img_features.shape[0]
        ctx_shift = self.meta_net(img_features)
        ctx = self.ctx.unsqueeze(0) + ctx_shift
        ctx = ctx.unsqueeze(1).expand(-1, self.n_cls, -1, -1)
        prefix = self.token_prefix.unsqueeze(0).expand(batch_size, -1, -1, -1)
        suffix = self.token_suffix.unsqueeze(0).expand(batch_size, -1, -1, -1)
        prompts = torch.cat([prefix, ctx, suffix], dim=2)
        return prompts


class TextEncoder(nn.Module):
    """Text encoder (CONCH)"""

    def __init__(self, clip_model, model_type='CONCH_V1'):
        super().__init__()

        self.text_encoder = clip_model.text
        if hasattr(self.text_encoder, 'transformer'):
            self.transformer = self.text_encoder.transformer
        if hasattr(self.text_encoder, 'positional_embedding'):
            self.positional_embedding = self.text_encoder.positional_embedding
        if hasattr(self.text_encoder, 'ln_final'):
            self.ln_final = self.text_encoder.ln_final
        if hasattr(self.text_encoder, 'text_projection'):
            self.text_projection = self.text_encoder.text_projection

    def forward(self, prompts, tokenized_prompts):
        seq_len = prompts.shape[1]
        x = prompts + self.positional_embedding[:seq_len, :]
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x)

        row_indices = torch.arange(x.shape[0], device=x.device)
        eot_indices = tokenized_prompts.argmax(dim=-1).to(x.device)

        if x.shape[0] != tokenized_prompts.shape[0]:
            repeats = x.shape[0] // tokenized_prompts.shape[0]
            eot_indices = eot_indices.repeat(repeats)

        x = x[row_indices, eot_indices] @ self.text_projection
        return x


def has_CONCH():
    """Check if CONCH v1 is available"""
    try:
        from external.conch.open_clip_custom import create_model_from_pretrained  # noqa: F401
        return True
    except Exception:
        return False


# =========================================================================
# Main model ConVL
# =========================================================================


class ConVL(nn.Module):
    """
    Args:
        dim_in: Input feature dimension of patches.
        emb_dim: Embedding dimension after projection.
        n_protos: Number of prompt prototypes / concepts.
        n_classes: Number of output classes (or survival bins).
        dropout: Dropout rate for gated attention path.
        text_prompt_path: Path to concepts.json.
        dataset_name: Dataset key for selecting concepts.
        survival: Whether to output hazards instead of class logits.
        concept_weight: Weight to blend concept logits with main logits.
        w_er: Weight for distribution alignment loss.
        w_clst: Weight for instance clustering regularizer.
        w_concept_clst: Weight for concept clustering regularizer.
        encoder_model: Text encoder type, "CONCH_V1" only.
        use_ot_loss: Use Sinkhorn OT loss instead of KL divergence.
        concept_agg_mode: Concept aggregation mode for concept branch.
        attention_temperature: Temperature scaling for attention weights.
        
        # --- [Ablation study parameters] ---
        use_distribution_alignment: If False, disable distribution alignment loss (Ablation Study 1).
            Default: True. When False, w_er * dist_loss_val will be set to 0.
        use_cross_attention: If False, use Gated Attention instead of Cross-Attention (Ablation Study 2).
            Default: True. When False, uses Attn_Net_Gated instead of CrossAttentionAdapter.
        use_instance_conditioned_prompt: If False, use static PromptLearner instead of 
            InstanceConditionedPromptLearner (Ablation Study 3). Default: True.
        
        Note: Instance-conditioned dynamic prompts and cross-attention are enabled by default.
    """

    def __init__(
            self,
            dim_in: int = 1024,
            emb_dim: int = 512,
            n_protos: int = 16,
            n_classes: int = 4,
            dropout: float = 0.25,
            text_prompt_path: str = None,
            dataset_name: str = None,
            survival: bool = False,
            concept_weight: float = 0.5,
            w_er: float = 0.5,
            w_clst: float = -0.5,
            w_concept_clst: float = -0.2,
            encoder_model: str = "CONCH_V1",
            use_ot_loss: bool = False,
            concept_agg_mode: str = "mean",
            attention_temperature: float = 0.01,
            use_distribution_alignment: bool = True,
            use_cross_attention: bool = True,
            use_instance_conditioned_prompt: bool = True
    ):

        super().__init__()
        self.dim_in = dim_in
        self.emb_dim = emb_dim
        self.n_classes = n_classes
        self.survival = survival
        self.concept_weight = concept_weight
        self.encoder_model = encoder_model

        self.use_ot_loss = use_ot_loss
        self.concept_agg_mode = concept_agg_mode

        self.use_distribution_alignment = use_distribution_alignment
        self.use_cross_attention = use_cross_attention
        self.use_instance_conditioned_prompt = use_instance_conditioned_prompt

        self.w_er = w_er
        self.w_clst = w_clst
        self.w_concept_clst = w_concept_clst

        # 1. Initialize CONCH
        if encoder_model.upper() == "CONCH_V1":
            if not has_CONCH():
                raise ValueError("CONCH v1 is not available. Please install conch package.")
            from external.conch.open_clip_custom import create_model_from_pretrained

            conch_ckpt = os.environ.get('CONCH_CKPT_PATH')
            if not conch_ckpt or not os.path.exists(conch_ckpt):
                raise ValueError("Please set environment variable CONCH_CKPT_PATH to the path of conch pytorch_model.bin")
            clip_model, preprocess = create_model_from_pretrained("conch_ViT-B-16", conch_ckpt)
            self.feature_dim = 512
        else:
            raise ValueError(f"Unsupported encoder_model: {encoder_model}. Only CONCH_V1 is supported.")

        clip_model.eval()
        clip_model = clip_model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.clip_model = clip_model

        # 2. Load concepts from JSON
        self.text_prompt = self._load_concepts_from_json(text_prompt_path=text_prompt_path,
                                                         dataset_name=dataset_name)
        self.num_concepts = len(self.text_prompt)

        # 3. Prompt Learner
        if self.use_instance_conditioned_prompt:
            self.prompt_learner = InstanceConditionedPromptLearner(
                classnames=self.text_prompt,
                clip_model=clip_model.float(),
                prototype_number=n_protos,
                vis_dim=emb_dim,
                model_type=encoder_model
            )
        else:
            self.prompt_learner = PromptLearner(
                classnames=self.text_prompt,
                clip_model=clip_model.float(),
                prototype_number=n_protos,
                model_type=encoder_model
            )

        self.text_encoder = TextEncoder(clip_model.float(), model_type=self.encoder_model)

        # 4. Attention module
        if self.use_cross_attention:
            self.attention_net = CrossAttentionAdapter(
                L=emb_dim, n_concept=self.num_concepts, n_classes=n_classes, temperature=attention_temperature
            )
        else:
            self.attention_net = Attn_Net_Gated(
                L=emb_dim, D=emb_dim // 2, dropout=bool(dropout),
                n_concept=self.num_concepts, n_classes=n_classes
            )

        # 5. Loss function
        if self.use_distribution_alignment:
            if self.use_ot_loss:
                self.dist_loss = SinkhornLoss()
            else:
                self.dist_loss = KL_Divergence_Loss()
        else:
            self.dist_loss = None

        fc_layers = [nn.Linear(dim_in, emb_dim), nn.ReLU()]
        if dropout:
            fc_layers.append(nn.Dropout(dropout))
        self.fc_patch = nn.Sequential(*fc_layers)

        self.fc_concept = nn.Sequential(nn.Linear(self.feature_dim, emb_dim), nn.ReLU())

        self.classifier = nn.Linear(emb_dim, n_classes)
        self.concept_pred_classifier = nn.Linear(emb_dim, n_classes)

    def _load_concepts_from_json(self, text_prompt_path, dataset_name):
        """
        Load concept strings from concepts.json for the given dataset.
        dataset_name can be: "BLCA", "BRCA", "CO&RE", etc., or a path containing TCGA.
        Returns: list[str] of concept strings.
        """
        with open(text_prompt_path, "r", encoding="utf-8") as f:
            all_concepts = json.load(f)

        s = dataset_name.upper()

        if s in {"COADREAD"}:
            key = "CO&RE"
        else:
            key = s

        valid_keys = {"BLCA", "BRCA", "CO&RE", "GBMLGG", "KIRC", "KIRP", "LUAD", "LUSC", "SARC", "UCEC", "CESC", "ESCA",
                      "HNSC", "LIHC", "PAAD", "SKCM", "STAD"}
        if key not in valid_keys:
            raise ValueError(
                f'Unrecognized dataset name "{dataset_name}" (mapped key="{key}"). '
                f"Valid keys in concepts.json: {valid_keys}"
            )

        phenotypes = all_concepts[key]["phenotypes"]

        concept_strings = []
        for item in phenotypes:
            name = (item.get("name_en") or "").strip()
            desc = (item.get("description") or "").strip()

            if name and desc:
                concept_strings.append(f"{name}: {desc}")
            elif name:
                concept_strings.append(name)
            elif desc:
                concept_strings.append(desc)

        return concept_strings

    def aggregate_concepts(self, concept_A):
        """Aggregate concept attention with multiple modes.

        Args:
            concept_A: (N, P) attention matrix, N=patches, P=concepts

        Returns:
            concept_score: (P,) aggregated score per concept
        """
        if self.concept_agg_mode == 'max':
            concept_score, _ = torch.max(concept_A, dim=0)
        elif self.concept_agg_mode == 'mean':
            concept_score = torch.mean(concept_A, dim=0)
        elif self.concept_agg_mode == 'sum':
            concept_score = torch.sum(concept_A, dim=0) / concept_A.shape[0]
        elif self.concept_agg_mode == 'attention_weighted':
            concept_soft = F.softmax(concept_A, dim=1)
            concept_score = torch.mean(concept_soft, dim=0)
        elif self.concept_agg_mode == 'topk_mean':
            k = min(5, concept_A.shape[0])
            topk_values, _ = torch.topk(concept_A, k, dim=0)
            concept_score = torch.mean(topk_values, dim=0)
        else:
            concept_score = torch.mean(concept_A, dim=0)

        return concept_score

    def compute_clustering_loss(self, concept_soft, h_emb):
        """Compute clustering regularization loss (max-based).

        Args:
            concept_soft: (N, P) concept attention distribution (softmax)
            h_emb: (N, d) patch embeddings

        Returns:
            loss_clst: instance clustering regularization
            loss_concept_clst: concept clustering regularization
        """
        loss_clst = torch.mean(torch.max(concept_soft, dim=1)[0])
        loss_concept_clst = torch.mean(torch.max(concept_soft, dim=0)[0])
        return loss_clst, loss_concept_clst

    def forward(self, **kwargs):
        """Forward for a bag of patch features.

        Args:
            data: Tensor shaped (N, dim_in) or (1, N, dim_in).

        Returns:
            Dict with logits/probabilities (or hazards when survival=True) and concept_loss.
        """
        h = kwargs['data'].float()

        if h.dim() == 3:
            h = h.squeeze(0)

        h_emb = self.fc_concept(h)

        # Step 1: Prompt generation
        if self.use_instance_conditioned_prompt:
            slide_proxy = torch.mean(h_emb, dim=0, keepdim=True)
            prompts = self.prompt_learner(slide_proxy)
            prompts = prompts.squeeze(0)
        else:
            prompts = self.prompt_learner()

        # Step 2: Text encoding
        tokenized = self.prompt_learner.tokenized_prompts
        concept_feats = self.text_encoder(prompts, tokenized)
        concept_emb = self.fc_concept(concept_feats)

        # Step 3: Cross-attention or Gated Attention
        if self.use_cross_attention:
            concept_emb, concept_A, A_raw = self.attention_net(concept_emb, h_emb)
            if concept_emb.dim() == 3:
                concept_emb = concept_emb.squeeze(0)
        else:
            concept_A, A_raw = self.attention_net(concept_emb, h_emb)

        # Main branch aggregation
        A_raw_t = A_raw.transpose(0, 1)
        A = F.softmax(A_raw_t, dim=1)
        M = torch.mm(A, h_emb)
        z = M.mean(dim=0, keepdim=True)
        logits_main = self.classifier(z)

        # Concept branch aggregation
        concept_score = self.aggregate_concepts(concept_A)

        if self.concept_agg_mode == 'attention_weighted':
            concept_score = concept_score.unsqueeze(0)
        else:
            concept_score = concept_score / (torch.max(concept_score) + 1e-8)
            concept_score = F.softmax(concept_score.unsqueeze(0), dim=1)

        concept_M = torch.mm(concept_score, concept_emb)
        concept_logits = self.concept_pred_classifier(concept_M)

        # Step 4: Loss computation
        if self.use_distribution_alignment and self.dist_loss is not None:
            dist_loss_val = self.dist_loss(logits_main, concept_logits)
        else:
            dist_loss_val = torch.tensor(0.0, device=logits_main.device)

        concept_soft = F.softmax(concept_A, dim=1)
        loss_clst, loss_concept_clst = self.compute_clustering_loss(concept_soft, h_emb)

        concept_loss = (
                (self.w_er * dist_loss_val if self.use_distribution_alignment else 0.0)
                + self.w_clst * loss_clst
                + self.w_concept_clst * loss_concept_clst
        )

        logits = logits_main * (1.0 - self.concept_weight) + concept_logits * self.concept_weight

        if self.survival:
            hazards = torch.sigmoid(logits)
            S = torch.cumprod(1 - hazards, dim=1)
            Y_hat = torch.argmax(logits, dim=1)
            results_dict = {
                "hazards": hazards,
                "S": S,
                "Y_hat": Y_hat,
                "concept_loss": concept_loss,
            }
        else:
            Y_prob = F.softmax(logits, dim=1)
            Y_hat = torch.topk(logits, 1, dim=1)[1]
            results_dict = {
                "logits": logits,
                "Y_prob": Y_prob,
                "Y_hat": Y_hat,
                "concept_loss": concept_loss,
            }

        results_dict["concept_A"] = concept_A
        results_dict["concept_soft"] = concept_soft
        results_dict["concept_strings"] = self.text_prompt
        results_dict["A_raw"] = A_raw
        results_dict["A"] = A
        results_dict["dist_loss_val"] = dist_loss_val
        results_dict["loss_clst"] = loss_clst
        results_dict["loss_concept_clst"] = loss_concept_clst
        results_dict["w_er"] = self.w_er
        results_dict["w_clst"] = self.w_clst
        results_dict["w_concept_clst"] = self.w_concept_clst
        results_dict["concept_loss"] = concept_loss
        results_dict["use_distribution_alignment"] = self.use_distribution_alignment
        results_dict["use_cross_attention"] = self.use_cross_attention
        results_dict["use_instance_conditioned_prompt"] = self.use_instance_conditioned_prompt

        return results_dict