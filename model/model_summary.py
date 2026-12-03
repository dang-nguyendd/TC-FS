from model.xlstm_model_f import PhysicsInformedxLSTM
import torch


BATCH_SIZE = 32
SEQUENCE_LENGTH = 12

# Example: 20 sequential features
X = torch.randn(32, 12, 20)

# Six physical features
P = torch.randn(32, 12, 6)

model = PhysicsInformedxLSTM(
    input_features=20,
    physics_features=6,
    embedding_dim=128,
    num_blocks=3,
    num_heads=4,
    context_length=12
)

output = model(X, P)

print(output["prediction"].shape)
# torch.Size([32, 12])

# 1. Print PyTorch Architecture & Parameter Summary
print("=== MODEL ARCHITECTURE ===")
print(model)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTotal Parameters:     {total_params:,}")
print(f"Trainable Parameters: {trainable_params:,}")
print(f"Estimated FP32 Size:  {total_params * 4 / (1024**2):.2f} MB\n")
