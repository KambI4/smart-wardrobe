"""Small trainable projections on cached frozen CLIP embeddings."""
import torch
from torch import nn
from torch.nn import functional as F


class ProjectionAdapters(nn.Module):
    def __init__(self, dimension=512):
        super().__init__()
        self.image = nn.Linear(dimension, dimension, bias=False)
        self.text = nn.Linear(dimension, dimension, bias=False)
        nn.init.eye_(self.image.weight)
        nn.init.eye_(self.text.weight)

    def images(self, features):
        return F.normalize(self.image(features), dim=-1)

    def texts(self, features):
        return F.normalize(self.text(features), dim=-1)


def contrastive_loss(images, texts, labels, temperature=.07):
    scores = images @ texts.T / temperature
    positives = labels[:, None].eq(labels[None, :]).float()
    target = positives / positives.sum(dim=1, keepdim=True)
    return -(target * F.log_softmax(scores, dim=1)).sum(dim=1).mean() / 2 - (
        target * F.log_softmax(scores.T, dim=1)).sum(dim=1).mean() / 2


class ProjectionTrainer:
    def __init__(self, model, learning_rate=1e-4, weight_decay=.01, temperature=.07):
        self.model = model
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.temperature = temperature

    def step(self, images, texts, labels):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss = contrastive_loss(self.model.images(images), self.model.texts(texts), labels, self.temperature)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def save(self, path, metadata):
        torch.save({"state_dict": self.model.state_dict(), "metadata": metadata,
                    "optimizer": self.optimizer.state_dict()}, path)

    @staticmethod
    def load(path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = ProjectionAdapters(checkpoint["state_dict"]["image.weight"].shape[0])
        model.load_state_dict(checkpoint["state_dict"])
        return model.eval(), checkpoint["metadata"]
