import torch
import torch.nn as nn
import warnings
from typing import Optional, List
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


class EmbeddingClassifierConfig(PretrainedConfig):
    """
    Configuration class for the EmbeddingClassifier.
    
    This class stores the model's architectural parameters and is essential for
    saving, loading, and sharing the model via the Hugging Face Hub.
    
    Args:
        embedding_dim (int, optional): The dimensionality of the input embeddings. 
            Defaults to 3072 (scFOundation output dimension).
        num_labels (int, optional): The number of classes for classification. 
            Defaults to 2.
        hidden_dims (List[int], optional): List of hidden layer dimensions. 
            Empty list means single linear layer. Defaults to [512].
        dropout (float, optional): Dropout probability for regularization. 
            Defaults to 0.1.
        activation (str, optional): Activation function ('relu', 'gelu', 'tanh'). 
            Defaults to 'gelu'.
        use_layer_norm (bool, optional): Whether to apply layer normalization 
            to input embeddings. Defaults to True.
        class_weights (List[float], optional): Weights for each class in loss 
            calculation. None means equal weights. Defaults to None.
        label_smoothing (float, optional): Label smoothing factor for cross-entropy loss. 
            Defaults to 0.0.
    """
    model_type = "embedding_classifier"
    
    def __init__(
        self,
        embedding_dim: int = 3072,  # Fixed to match scFOundation
        num_labels: int = 2,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_layer_norm: bool = True,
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
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing
        
        # Validation warning for non-standard embedding dimensions
        if embedding_dim != 3072:
            warnings.warn(
                f"embedding_dim={embedding_dim} does not match scFOundation's "
                f"output dimension of 3072. Ensure this is intentional.",
                UserWarning
            )


class EmbeddingClassifier(PreTrainedModel):
    """
    A configurable neural network for classifying pre-computed embeddings.
    
    This model is designed for seamless integration with the Hugging Face ecosystem,
    including the Trainer API and the Model Hub. It supports multi-layer architectures
    with regularization for robust classification of high-dimensional embeddings.
    
    Architecture:
        - Optional Layer Normalization
        - Configurable hidden layers with dropout
        - Non-linear activations (ReLU, GELU, Tanh)
        - Final linear classification layer
    """
    config_class = EmbeddingClassifierConfig
    
    def __init__(self, config: EmbeddingClassifierConfig):
        """
        Initializes the model from its configuration.
        
        Args:
            config (EmbeddingClassifierConfig): The model's configuration object.
        """
        super().__init__(config)
        self.num_labels = config.num_labels
        
        # Build multi-layer classifier architecture
        layers = []
        
        # Optional input layer normalization
        if config.use_layer_norm:
            layers.append(nn.LayerNorm(config.embedding_dim))
        
        # Build hidden layers
        input_dim = config.embedding_dim
        for hidden_dim in config.hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(self._get_activation(config.activation))
            layers.append(nn.Dropout(config.dropout))
            input_dim = hidden_dim
        
        # Final classification layer
        layers.append(nn.Linear(input_dim, self.num_labels))
        
        self.classifier = nn.Sequential(*layers)
        
        # Configure loss function with optional class weights
        weight = None
        if config.class_weights is not None:
            weight = torch.tensor(config.class_weights, dtype=torch.float32)
        
        self.loss_fct = nn.CrossEntropyLoss(
            weight=weight,
            label_smoothing=config.label_smoothing
        )
        
        # Initialize weights for better training stability
        self._init_weights()
    
    def _get_activation(self, activation: str) -> nn.Module:
        """
        Returns the appropriate activation function.
        
        Args:
            activation (str): Name of the activation function.
        
        Returns:
            nn.Module: The activation function module.
        """
        activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "tanh": nn.Tanh(),
        }
        return activations.get(activation.lower(), nn.GELU())
    
    def _init_weights(self):
        """
        Initialize model weights using Xavier uniform initialization
        for better gradient flow in deep networks.
        """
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
        """
        Performs the forward pass of the model.
        
        The method accepts pre-computed embeddings and calculates logits. If labels
        are provided, it also computes the cross-entropy loss.
        
        Args:
            embedding (torch.Tensor): A tensor of shape (batch_size, embedding_dim)
                containing the input embeddings.
            labels (Optional[torch.Tensor], optional): A tensor of shape (batch_size,)
                containing the true labels for loss calculation. Defaults to None.
            return_dict (Optional[bool], optional): Whether to return a ModelOutput 
                object instead of a tuple. Defaults to None (uses config default).
        
        Returns:
            SequenceClassifierOutput or tuple: A dictionary/object containing the loss 
                (if labels are provided) and the logits. Compatible with HuggingFace Trainer.
        
        Raises:
            ValueError: If input embedding dimension doesn't match configured dimension.
            AssertionError: If NaN values are detected in input embeddings.
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        # Validate input dimensionality
        if embedding.shape[-1] != self.config.embedding_dim:
            raise ValueError(
                f"Input embedding dimension ({embedding.shape[-1]}) does not "
                f"match configured dimension ({self.config.embedding_dim}). "
                f"For scFOundation embeddings, use embedding_dim=3072."
            )
        
        # Check for NaN values in inputs
        assert not torch.isnan(embedding).any(), \
            "NaN detected in input embeddings. Check your data preprocessing."
        
        # Pass embeddings through the classifier
        logits = self.classifier(embedding)
        
        # Calculate loss if labels are provided
        loss = None
        if labels is not None:
            loss = self.loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
        
        # Return in requested format
        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output
        
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
        )
    
    def get_input_embeddings(self):
        """
        Returns None as this model doesn't have trainable input embeddings.
        Required for HuggingFace compatibility.
        """
        return None
    
    def set_input_embeddings(self, value):
        """
        No-op as this model doesn't have trainable input embeddings.
        Required for HuggingFace compatibility.
        """
        pass