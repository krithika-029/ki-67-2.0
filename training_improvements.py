
# TRAINING IMPROVEMENTS FOR 95%+ ACCURACY

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import WeightedRandomSampler

# 1. CLASS-BALANCED FOCAL LOSS
class ImprovedFocalLoss(nn.Module):
    def __init__(self, alpha=3.0, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_loss = alpha_t * (1 - pt)**self.gamma * ce_loss
        return focal_loss.mean()

# 2. CLASS-BALANCED SAMPLING
def create_balanced_sampler(labels):
    class_counts = torch.bincount(labels)
    class_weights = 1.0 / class_counts.float()
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(sample_weights, len(sample_weights))

# 3. OPTIMAL THRESHOLD PREDICTION
def predict_with_optimal_threshold(model, data_loader, threshold=0.10):
    model.eval()
    predictions = []
    with torch.no_grad():
        for data, _ in data_loader:
            outputs = model(data)
            probs = F.softmax(outputs, dim=1)[:, 1]  # Positive class probability
            preds = (probs >= threshold).long()
            predictions.extend(preds.cpu().numpy())
    return predictions

# 4. ENHANCED TRAINING LOOP
def train_improved_model(model, train_loader, val_loader, num_epochs=50):
    focal_loss = ImprovedFocalLoss(alpha=3.0, gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    best_accuracy = 0
    for epoch in range(num_epochs):
        model.train()
        for data, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(data)
            loss = focal_loss(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        # Validation with optimal threshold
        val_accuracy = validate_with_threshold(model, val_loader, threshold=0.10)
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), 'best_improved_model.pth')
        
        scheduler.step()
    
    return best_accuracy
