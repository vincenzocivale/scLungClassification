import torch
import torch.nn as nn
import warnings
from typing import Optional, List
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


import torch
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig
from transformers.modeling_outputs import SequenceClassifierOutput
from typing import Optional, List
import warnings


class EmbeddingClassifierConfig(PretrainedConfig):
    model_type = "embedding_classifier"
    
    def __init__(
        self,
        embedding_dim: int = 3072,
        num_labels: int = 2,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_layer_norm: bool = True,
        use_residual: bool = True,  # NEW
        class_weights: Optional[List[float]] = None,
        label_smoothing: float = 0.0,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.num_labels = num_labels
        self.hidden_dims = hidden_dims if hidden_dims is not None else [512]
        self.dropout = dropout
        self.activation = activation
        self.use_layer_norm = use_layer_norm
        self.use_residual = use_residual
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing
        
        if embedding_dim != 3072:
            warnings.warn(
                f"embedding_dim={embedding_dim} does not match scFOundation's "
                f"output dimension of 3072. Ensure this is intentional.",
                UserWarning
            )


class ResidualBlock(nn.Module):
    """Residual block with projection if dimensions don't match"""
    def __init__(self, input_dim, output_dim, dropout, activation):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.activation = self._get_activation(activation)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(output_dim)
        
        # Projection for residual connection if dims don't match
        self.projection = None
        if input_dim != output_dim:
            self.projection = nn.Linear(input_dim, output_dim)
    
    def _get_activation(self, activation: str):
        activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "tanh": nn.Tanh(),
        }
        return activations.get(activation.lower(), nn.GELU())
    
    def forward(self, x):
        residual = x if self.projection is None else self.projection(x)
        out = self.linear(x)
        out = self.activation(out)
        out = self.dropout(out)
        out = self.norm(out + residual)
        return out


class EmbeddingClassifier(PreTrainedModel):
    config_class = EmbeddingClassifierConfig
    
    def __init__(self, config: EmbeddingClassifierConfig):
        super().__init__(config)
        self.num_labels = config.num_labels
        
        layers = []
        
        # Optional input normalization
        if config.use_layer_norm:
            layers.append(nn.LayerNorm(config.embedding_dim))
        
        # Build architecture with or without residual connections
        input_dim = config.embedding_dim
        
        if config.use_residual and len(config.hidden_dims) > 0:
            # Use residual blocks
            for hidden_dim in config.hidden_dims:
                layers.append(ResidualBlock(
                    input_dim, 
                    hidden_dim, 
                    config.dropout, 
                    config.activation
                ))
                input_dim = hidden_dim
        else:
            # Original architecture without residuals
            for hidden_dim in config.hidden_dims:
                layers.append(nn.Linear(input_dim, hidden_dim))
                layers.append(self._get_activation(config.activation))
                layers.append(nn.Dropout(config.dropout))
                input_dim = hidden_dim
        
        self.encoder = nn.Sequential(*layers) if layers else nn.Identity()
        
        # Classification head
        self.classifier = nn.Linear(input_dim, self.num_labels)
        
        # Loss function
        weight = None
        if config.class_weights is not None:
            weight = torch.tensor(config.class_weights, dtype=torch.float32)
        
        self.loss_fct = nn.CrossEntropyLoss(
            weight=weight,
            label_smoothing=config.label_smoothing
        )
        
        self._init_weights()
    
    def _get_activation(self, activation: str) -> nn.Module:
        activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "tanh": nn.Tanh(),
        }
        return activations.get(activation.lower(), nn.GELU())
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        embedding: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_dict: Optional[bool] = None,
        **kwargs
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        if embedding.shape[-1] != self.config.embedding_dim:
            raise ValueError(
                f"Input embedding dimension ({embedding.shape[-1]}) does not "
                f"match configured dimension ({self.config.embedding_dim})."
            )
        
        assert not torch.isnan(embedding).any(), \
            "NaN detected in input embeddings."
        
        # Encode then classify
        features = self.encoder(embedding)
        logits = self.classifier(features)
        
        loss = None
        if labels is not None:
            loss = self.loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
        
        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output
        
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
        )
    
    def get_input_embeddings(self):
        return None
    
    def set_input_embeddings(self, value):
        pass


class AttentionClassifierConfig(PretrainedConfig):
    model_type = "attention_classifier"
    
    def __init__(
        self,
        embedding_dim: int = 3072,
        num_labels: int = 2,
        num_heads: int = 8,
        num_layers: int = 2,
        hidden_dim: int = 2048,
        dropout: float = 0.1,
        class_weights: Optional[List[float]] = None,
        label_smoothing: float = 0.0,
        architecture: str = "attention",  # "attention", "wide", "bottleneck"
        **kwargs
    ):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.num_labels = num_labels
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing
        self.architecture = architecture


class AttentionBlock(nn.Module):
    """Self-attention block for processing embeddings"""
    def __init__(self, dim, num_heads, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        # x shape: (batch, dim)
        # Add sequence dimension for attention
        x = x.unsqueeze(1)  # (batch, 1, dim)
        
        # Self-attention with residual
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        
        # MLP with residual
        x = self.norm2(x + self.mlp(x))
        
        return x.squeeze(1)  # (batch, dim)


class AttentionClassifier(PreTrainedModel):
    """Multiple architecture options for embedding classification"""
    config_class = AttentionClassifierConfig
    
    def __init__(self, config: AttentionClassifierConfig):
        super().__init__(config)
        self.num_labels = config.num_labels
        
        if config.architecture == "attention":
            # Architecture 1: Self-attention layers
            self.input_proj = nn.Linear(config.embedding_dim, config.hidden_dim)
            self.blocks = nn.ModuleList([
                AttentionBlock(config.hidden_dim, config.num_heads, config.dropout)
                for _ in range(config.num_layers)
            ])
            self.norm = nn.LayerNorm(config.hidden_dim)
            self.classifier = nn.Linear(config.hidden_dim, config.num_labels)
            
        elif config.architecture == "wide":
            # Architecture 2: Very wide single layer
            self.encoder = nn.Sequential(
                nn.LayerNorm(config.embedding_dim),
                nn.Linear(config.embedding_dim, config.hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim, config.hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.classifier = nn.Linear(config.hidden_dim, config.num_labels)
            
        elif config.architecture == "bottleneck":
            # Architecture 3: Bottleneck with expansion
            bottleneck = config.embedding_dim // 4
            self.encoder = nn.Sequential(
                nn.LayerNorm(config.embedding_dim),
                # Compress
                nn.Linear(config.embedding_dim, bottleneck),
                nn.GELU(),
                nn.Dropout(config.dropout),
                # Expand back
                nn.Linear(bottleneck, config.hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim, config.hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.classifier = nn.Linear(config.hidden_dim, config.num_labels)
        
        # Loss function
        weight = None
        if config.class_weights is not None:
            weight = torch.tensor(config.class_weights, dtype=torch.float32)
        
        self.loss_fct = nn.CrossEntropyLoss(
            weight=weight,
            label_smoothing=config.label_smoothing
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        embedding: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_dict: Optional[bool] = None,
        **kwargs
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        if self.config.architecture == "attention":
            x = self.input_proj(embedding)
            for block in self.blocks:
                x = block(x)
            x = self.norm(x)
            logits = self.classifier(x)
        else:
            x = self.encoder(embedding)
            logits = self.classifier(x)
        
        loss = None
        if labels is not None:
            loss = self.loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
        
        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output
        
        return SequenceClassifierOutput(loss=loss, logits=logits)
    
    def get_input_embeddings(self):
        return None
    
    def set_input_embeddings(self, value):
        pass

class EnsembleClassifierConfig(PretrainedConfig):
    model_type = "ensemble_classifier"
    
    def __init__(
        self,
        embedding_dim: int = 3072,
        num_labels: int = 2,
        num_models: int = 5,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_layer_norm: bool = True,
        class_weights: Optional[List[float]] = None,
        label_smoothing: float = 0.0,
        ensemble_method: str = "average",  # "average" or "voting"
        **kwargs
    ):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.num_labels = num_labels
        self.num_models = num_models
        self.hidden_dims = hidden_dims if hidden_dims is not None else [512]
        self.dropout = dropout
        self.activation = activation
        self.use_layer_norm = use_layer_norm
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing
        self.ensemble_method = ensemble_method


class SingleClassifier(nn.Module):
    """Individual classifier in the ensemble"""
    def __init__(self, config, seed=None):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        
        layers = []
        
        if config.use_layer_norm:
            layers.append(nn.LayerNorm(config.embedding_dim))
        
        input_dim = config.embedding_dim
        for hidden_dim in config.hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(self._get_activation(config.activation))
            layers.append(nn.Dropout(config.dropout))
            input_dim = hidden_dim
        
        layers.append(nn.Linear(input_dim, config.num_labels))
        self.classifier = nn.Sequential(*layers)
        self._init_weights()
    
    def _get_activation(self, activation: str):
        activations = {"relu": nn.ReLU(), "gelu": nn.GELU(), "tanh": nn.Tanh()}
        return activations.get(activation.lower(), nn.GELU())
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, embedding):
        return self.classifier(embedding)


class EnsembleClassifier(PreTrainedModel):
    """Ensemble of multiple classifiers with different initializations"""
    config_class = EnsembleClassifierConfig
    
    def __init__(self, config: EnsembleClassifierConfig):
        super().__init__(config)
        self.num_labels = config.num_labels
        
        # Create ensemble of models with different random seeds
        self.models = nn.ModuleList([
            SingleClassifier(config, seed=42 + i) 
            for i in range(config.num_models)
        ])
        
        # Loss function
        weight = None
        if config.class_weights is not None:
            weight = torch.tensor(config.class_weights, dtype=torch.float32)
        
        self.loss_fct = nn.CrossEntropyLoss(
            weight=weight,
            label_smoothing=config.label_smoothing
        )
    
    def forward(
        self,
        embedding: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_dict: Optional[bool] = None,
        **kwargs
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        # Get predictions from all models
        all_logits = torch.stack([model(embedding) for model in self.models])
        
        # Ensemble logits (average)
        logits = all_logits.mean(dim=0)
        
        # Calculate loss
        loss = None
        if labels is not None:
            # Option 1: Loss on averaged logits
            loss = self.loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            
            # Option 2: Average loss across all models (uncomment if preferred)
            # losses = [self.loss_fct(l.view(-1, self.num_labels), labels.view(-1)) 
            #           for l in all_logits]
            # loss = torch.stack(losses).mean()
        
        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output
        
        return SequenceClassifierOutput(loss=loss, logits=logits)
    
    def get_input_embeddings(self):
        return None
    
    def set_input_embeddings(self, value):
        pass