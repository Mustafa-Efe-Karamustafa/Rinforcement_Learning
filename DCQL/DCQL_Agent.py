import random
import numpy as np
from collections import deque

import torch
from torch import nn
from torchinfo import summary


NB_ACTIONS = 3
IMG_HEIGHT = 40
IMG_WIDTH = 40
IMG_HISTORY = 4

OBSERVE_PERIOD = 2500
GAMMA = 0.975
BATCH_SIZE = 64

ExpReplay_CAPACITY = 2000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TorchModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer1 = nn.Sequential(
            nn.Conv2d(IMG_HISTORY, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64*10*10, 512),
            nn.ReLU(),
            nn.Linear(512, NB_ACTIONS),
        )

    def forward(self,x):
        return self.layer1(x)


class Agent:
    def __init__(self):
        self.CreateModel()
        self.ExpReplay = deque()
        self.steps = 0
        self.epsilon = 1.0

    def CreateModel(self):
        self.model = TorchModel().to(device)
        self.loss_fn = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=5e-4)

    def FindBestAction(self, state):
        if random.random() < self.epsilon or self.steps < OBSERVE_PERIOD:
            return random.randint(0, NB_ACTIONS - 1)
        else:
            q_value = self.model(state.to(device))
            best_action = torch.argmax(q_value,1).item()
            return best_action

    def CaptureSample(self,sample):
        self.ExpReplay.append(sample)
        if len(self.ExpReplay) > ExpReplay_CAPACITY:
            self.ExpReplay.popleft()

        self.steps += 1

        self.epsilon = 1.0
        if self.steps > OBSERVE_PERIOD:
            self.epsilon = 0.75
            if self.steps > 7000:
                self.epsilon = 0.5
            if self.steps > 14000:
                self.epsilon = 0.25
            if self.steps > 30000:
                self.epsilon = 0.15
            if self.steps > 45000:
                self.epsilon = 0.1
            if self.steps > 70000:
                self.epsilon = 0.05

    def Process(self):
        if self.steps > OBSERVE_PERIOD:
            minibatch = random.sample(self.ExpReplay, BATCH_SIZE)

            # Tüm minibatch'i tek seferde işle: (BATCH_SIZE, IMG_HISTORY, IMG_HEIGHT, IMG_WIDTH)
            inputs = torch.cat([sample[0] for sample in minibatch]).to(device)                 # state
            actions = torch.tensor([sample[1] for sample in minibatch], device=device)          # action
            rewards = torch.tensor([sample[2] for sample in minibatch], dtype=torch.float32, device=device)  # reward
            not_done = torch.tensor([sample[3] is not None for sample in minibatch], device=device)

            with torch.no_grad():
                targets = self.model(inputs)

                # next_state None ise hedef sadece ödül olur
                Q_sa = torch.zeros(BATCH_SIZE, device=device)
                if not_done.any():
                    next_states = torch.cat([sample[3] for sample in minibatch if sample[3] is not None]).to(device)
                    Q_sa[not_done] = self.model(next_states).max(1).values

                targets[torch.arange(BATCH_SIZE, device=device), actions] = rewards + GAMMA * Q_sa

            loss = self.loss_fn(self.model(inputs), targets)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()


if __name__ == "__main__":
    my_list = [1,2,3,4,5,6]
    print(my_list[2:3])

    model = TorchModel()
    summary(model, input_size=(1, IMG_HISTORY, IMG_HEIGHT, IMG_WIDTH),col_names=["input_size", "output_size", "num_params"])