import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import gymnasium as gym

class AttentionFeatureExtractorV9(BaseFeaturesExtractor):
    """
    V9 'Temporal Intelligence' Feature Extractor.
    Designed for Stable Baselines3 PPO.
    Uses Multi-Head Attention to process time-series dependencies in market data.
    """
    def __init__(self, observation_space: gym.Space, features_dim: int = 256, n_heads: int = 4, seq_len: int = 30, n_factors: int = 11):
        # We need to calculate the actual feature dimension after processing
        # In this implementation, we map to features_dim
        super(AttentionFeatureExtractorV9, self).__init__(observation_space, features_dim)
        
        self.seq_len = seq_len
        self.n_factors = n_factors
        
        # 1. Project raw factors to d_model space
        self.input_projection = nn.Linear(n_factors, 64)
        
        # 2. Positional Encoding (learned or sinus, here learned for simplicity in RL)
        self.pos_embedding = nn.Parameter(torch.zeros(1, seq_len, 64))
        
        # 3. Multi-Head Attention Block
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64, 
            nhead=n_heads, 
            dim_feedforward=128, 
            dropout=0.1,
            batch_first=True
        )
        self.attention_block = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # 4. Flatten and MLP to final features_dim
        self.flatten = nn.Flatten()
        self.out_projection = nn.Sequential(
            nn.Linear(64 * seq_len, 512),
            nn.ReLU(),
            nn.Linear(512, features_dim),
            nn.ReLU()
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Assumes observations contain a flattened sequence + account info.
        For simplicity in this research, we focus on the sequence part [Batch, seq_len * n_factors].
        """
        # 1. Un-flatten the observation window
        # Note: In production, the Env must provide the sequence in the first seq_len * n_factors indices.
        # Here we slice the first (seq_len * n_factors) elements.
        seq_data = observations[:, :self.seq_len * self.n_factors]
        x = seq_data.view(-1, self.seq_len, self.n_factors)
        
        # 2. Project and add positional context
        x = self.input_projection(x)
        x = x + self.pos_embedding
        
        # 3. Attention Forward
        x = self.attention_block(x)
        
        # 4. Map to feature space
        x = self.flatten(x)
        return self.out_projection(x)

if __name__ == "__main__":
    # Mock observation space: 30 steps * 11 factors = 330
    mock_obs_space = gym.spaces.Box(low=-1, high=1, shape=(330,), dtype=float)
    extractor = AttentionFeatureExtractorV9(mock_obs_space)
    
    # Mock batch: (Batch=4, Obs=330)
    test_tensor = torch.randn(4, 330)
    output = extractor(test_tensor)
    
    print("🚀 V9 Attention Feature Extractor (SB3 Compatible)")
    print(f"Input Data: {test_tensor.shape}")
    print(f"Latent Output (Alpha State): {output.shape}")
    print("✅ Successfully mapped sequence attention to decision features.")
