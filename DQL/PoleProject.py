import gymnasium as gym
import numpy as np
from collections import deque
import random
from time import sleep
import torch
from torch import nn
from torchinfo import summary
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.pt"



class MyTorchModel(nn.Module):
    def __init__(self, env):
        super().__init__()

        self.state_size = env.observation_space.shape[0]
        self.action_size = env.action_space.n

        self.layer1 = nn.Sequential(
            nn.Linear(in_features=self.state_size, out_features=48),
            nn.ReLU(),
            nn.Linear(in_features=48, out_features=self.action_size)
        )

    def forward(self, x):
        return self.layer1(x)


class DQLAgent:
    def __init__(self, env):
        # parameter / hyperparameter
        self.env = env
        self.state_size = env.observation_space.shape[0]
        self.action_size = 2  # env.action_space.n

        self.gamma = 0.95
        self.learning_rate = 0.001

        self.epsilon = 1  # explore
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

        self.memory = deque(maxlen=1000)

        self.build_model()

    def build_model(self):
        self.model = MyTorchModel(env=self.env)
        self.loss_fn = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

    def remember(self, state, action, reward, next_state, done):
        # storage
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        # acting explore or exploit
        if random.uniform(0, 1) <= self.epsilon:
            return self.env.action_space.sample()
        else:
            state = torch.tensor(state, dtype=torch.float32)  # numpy -> tensor, shape (1, 4)
            with torch.no_grad():  # sadece tahmin, gradyan gerekmiyor
                act_values = self.model(state)  # shape (1, 2)
            return act_values[0].argmax().item()  # en büyük Q değerinin indeksi (0 veya 1)

    def replay(self, batch_size):
        # training
        if len(self.memory) < batch_size:
            return
        minibatch = random.sample(self.memory, batch_size)
        for state, action, reward, next_state, done in minibatch:
            # 1) numpy -> tensor
            state = torch.tensor(state, dtype=torch.float32)
            next_state = torch.tensor(next_state, dtype=torch.float32)

            # 2) hedef değer (Bellman denklemi), gradyan akmasın diye no_grad
            if done:
                target = reward
            else:
                with torch.no_grad():
                    target = reward + self.gamma * self.model(next_state)[0].max().item()

            # 3) modelin şu anki tahmini (gradyan bunun üzerinden akacak)
            q_values = self.model(state)

            # 4) "doğru cevap": tahminin kopyası, sadece yapılan action'ın değeri değişiyor
            train_target = q_values.clone().detach()
            train_target[0][action] = target

            # 5) loss
            loss = self.loss_fn(q_values, train_target)

            # 6) Keras'taki fit()'in yaptığı iş
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    def adaptiveEGreedy(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


def run():
    env = gym.make("CartPole-v1")
    agent = DQLAgent(env)

    batch_size = 16
    episodes = 100
    times = []  # her episode'un time değeri
    best_avg = 0  # şimdiye kadarki en iyi ortalama
    for e in range(episodes):
        state, _ = env.reset()
        state = np.reshape(state, [1, 4])  # (4,) -> (1, 4)

        time = 0
        while True:
            action = agent.act(state)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = np.reshape(next_state, [1, 4])

            agent.remember(state, action, reward, next_state, done)
            state = next_state

            agent.replay(batch_size)
            agent.adaptiveEGreedy()

            time += 1
            if done:
                times.append(time)
                avg = np.mean(times[-10:])  # son 10 episode'un ortalaması
                print(f"Episode: {e}, time: {time}, avg: {avg:.1f}, epsilon: {agent.epsilon:.3f}")

                # ortalama rekor kırdıysa modeli kaydet
                if avg > best_avg:
                    best_avg = avg
                    MODEL_PATH.parent.mkdir(exist_ok=True)
                    torch.save(agent.model.state_dict(), MODEL_PATH)
                    print(f"  -> yeni en iyi model kaydedildi (avg: {best_avg:.1f})")
                break

    return env,agent



if __name__ == '__main__':
    #env,agent = run()
    print("--------Test Is Running---------")
    test_env = gym.make("CartPole-v1", render_mode="human")  # "human" modunda reset/step otomatik çizer
    agent = DQLAgent(test_env)
    agent.model.load_state_dict(torch.load(MODEL_PATH))
    agent.epsilon = 0  # sadece modelin kararları, rastgele hamle yok

    state, _ = test_env.reset()
    state = np.reshape(state, [1, 4])  # (4,) -> (1, 4)
    time = 0
    while True:
        action = agent.act(state)

        next_state, reward, terminated, truncated, _ = test_env.step(action)
        done = terminated or truncated

        next_state = np.reshape(next_state, [1, 4])
        state = next_state
        test_env.render()  # "human" modunda step zaten çiziyor, bu satır açıkça görünsün diye
        sleep(0.05)  # her adımda 50 ms bekle, animasyon yavaşlasın

        time += 1
        if done:
            print(f"Test time: {time}")
            break
    test_env.close()