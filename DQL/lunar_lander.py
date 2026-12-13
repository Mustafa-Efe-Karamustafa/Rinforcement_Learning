import gymnasium as gym
import numpy as np
from collections import deque
import random
from time import sleep
import torch
from torch import nn
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "Lunar_model.pt"



class DLModel(nn.Module):
    def __init__(self,env):
        super().__init__()

        self.state_size = env.observation_space.shape[0] #8
        self.action_size = env.action_space.n #4


        self.layer1 = nn.Sequential(
            nn.Linear(self.state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, self.action_size)
        )

    def forward(self, x):
        return self.layer1(x)


class DQLAgent:
    def __init__(self, env):
        # parameter / hyperparameter
        self.env = env


        self.gamma = 0.99
        self.learning_rate = 0.0005

        self.epsilon = 1  # explore
        self.epsilon_decay = 0.995  # her episode sonunda uygulanır
        self.epsilon_min = 0.01

        self.memory = deque(maxlen=100000)

        self.target_update_freq = 500  # kaç adımda bir target network güncellenecek
        self.train_steps = 0

        self.build_model()

    def build_model(self):
        self.model = DLModel(env=self.env)
        # target network: hedef Q değerlerini sabit tutar, öğrenmeyi kararlı yapar
        self.target_model = DLModel(env=self.env)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.loss_fn = nn.MSELoss()

    def remember(self, state, action, reward, next_state, terminated):
        # storage
        # zaman sınırı (truncated) gerçek bir son durum değil, bu yüzden sadece terminated saklanır
        self.memory.append((state, action, reward, next_state, terminated))

    def act(self, state):
        # acting explore or exploit
        if random.uniform(0, 1) <= self.epsilon:
            return self.env.action_space.sample()
        else:
            state = torch.tensor(state, dtype=torch.float32)
            with torch.no_grad():
                act_values = self.model(state)
            return act_values[0].argmax().item()

    def replay(self, batch_size):
        # training
        if len(self.memory) < batch_size:
            return
        minibatch = random.sample(self.memory, batch_size)

        # tüm batch tek seferde işlenir: (batch_size, 8)
        states = torch.tensor(np.concatenate([m[0] for m in minibatch]), dtype=torch.float32)
        actions = torch.tensor([m[1] for m in minibatch], dtype=torch.int64)
        rewards = torch.tensor([m[2] for m in minibatch], dtype=torch.float32)
        next_states = torch.tensor(np.concatenate([m[3] for m in minibatch]), dtype=torch.float32)
        terminateds = torch.tensor([m[4] for m in minibatch], dtype=torch.float32)

        with torch.no_grad():
            next_q = self.target_model(next_states).max(dim=1).values
            targets = rewards + self.gamma * next_q * (1 - terminateds)

        # sadece seçilen aksiyonun Q değeri hedefe çekilir
        q_values = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        loss = self.loss_fn(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.train_steps += 1
        if self.train_steps % self.target_update_freq == 0:
            self.target_model.load_state_dict(self.model.state_dict())

    def adaptiveEGreedy(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

def run(episodes=1000):
    env = gym.make("LunarLander-v3", continuous=False, gravity=-10.0,
                   enable_wind=False, wind_power=15.0, turbulence_power=1.5)
    agent = DQLAgent(env)

    batch_size = 64
    scores = []
    best_avg = -float("inf")
    for e in range(episodes):
        state, _ = env.reset()
        state = np.reshape(state, [1, 8])  # (8,) -> (1, 8)

        time = 0
        total_reward = 0
        while True:
            action = agent.act(state) #select an action

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = np.reshape(next_state, [1, 8])

            agent.remember(state, action, reward, next_state, terminated)
            state = next_state

            agent.replay(batch_size)

            time += 1
            total_reward += reward
            if done:
                agent.adaptiveEGreedy()
                scores.append(total_reward)
                avg = np.mean(scores[-100:])  # son 100 episode'un ortalama ödülü
                print(f"Episode: {e}, time: {time}, reward: {total_reward:.1f}, avg: {avg:.1f}, epsilon: {agent.epsilon:.3f}")

                # ortalama rekor kırdıysa modeli kaydet (en az 100 episode sonra, kısa ortalamalar yanıltıcı)
                if len(scores) >= 100 and avg > best_avg:
                    best_avg = avg
                    MODEL_PATH.parent.mkdir(exist_ok=True)
                    torch.save(agent.model.state_dict(), MODEL_PATH)
                    print(f"  -> yeni en iyi model kaydedildi (avg: {best_avg:.1f})")
                break

        # son 100 episode ortalaması 200'ü geçince ortam çözülmüş sayılır
        if len(scores) >= 100 and np.mean(scores[-100:]) >= 200:
            print(f"Ortam {e} episode'da çözüldü! (avg: {np.mean(scores[-100:]):.1f})")
            break

    return env,agent


if __name__ == '__main__':
    #env,agent = run()
    print("--------Test Is Running---------")
    test_env = gym.make("LunarLander-v3",render_mode = "human",continuous=False, gravity=-10.0,
               enable_wind=False, wind_power=15.0, turbulence_power=1.5)  # "human" modunda reset/step otomatik çizer
    agent = DQLAgent(test_env)
    agent.model.load_state_dict(torch.load(MODEL_PATH))
    agent.epsilon = 0  # sadece modelin kararları, rastgele hamle yok

    state, _ = test_env.reset()
    state = np.reshape(state, [1, 8])  # (8,) -> (1, 8)
    time = 0
    total_reward = 0
    while True:
        action = agent.act(state)

        next_state, reward, terminated, truncated, _ = test_env.step(action)
        done = terminated or truncated
        next_state = np.reshape(next_state, [1, 8])
        state = next_state
        total_reward += reward
        sleep(0.02)  # her adımda 20 ms bekle, animasyon yavaşlasın

        time += 1
        if done:
            print(f"Test time: {time}, reward: {total_reward:.1f}")
            break
    test_env.close()
