import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # hide TensorFlow C++ info/warning logs
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # hide oneDNN message

import pygame
import random
import gymnasium as gym
import numpy as np
from collections import deque
from keras.models import Sequential
from keras.layers import Dense, Input
from keras.optimizers import Adam
import torch
from torch import nn

# window size
WIDTH = 360
HEIGHT = 360
FPS = 30  # how fast game is

# colors # RGB
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)


class Player(pygame.sprite.Sprite):
    # sprite for the player
    def __init__(self):
        super().__init__()
        self.image = pygame.Surface((20, 20))
        self.image.fill(BLUE)
        self.rect = self.image.get_rect()

        self.radius = 10
        pygame.draw.circle(self.image,RED,self.rect.center,self.radius)

        self.rect.centerx = WIDTH / 2
        self.rect.bottom = HEIGHT - 1
        self.speedx = 0


    def update(self,action = None):
        self.speedx = 0
        key_state = pygame.key.get_pressed()

        if key_state[pygame.K_LEFT] or action == 0:
            self.speedx = -4
        elif key_state[pygame.K_RIGHT] or action == 1:
            self.speedx = 4
        else:
            self.speedx = 0

        self.rect.x += self.speedx

        if self.rect.right > WIDTH:
            self.rect.right = WIDTH
        if self.rect.left < 0:
            self.rect.left = 0

    def getCoordinates(self):
        return (self.rect.x,self.rect.y)


class Enemy(pygame.sprite.Sprite):
    def __init__(self):
        super().__init__()
        self.image = pygame.Surface((10, 10))
        self.image.fill(RED)
        self.rect = self.image.get_rect()

        self.radius = 5
        pygame.draw.circle(self.image, BLUE, self.rect.center, self.radius)

        self.rect.x = random.randrange(0,(WIDTH - 10))
        self.rect.y = random.randrange(2,6)

        self.speedx = 0
        self.speedy = 3

    def update(self):

        self.rect.x += self.speedx
        self.rect.y += self.speedy

        if self.rect.top > HEIGHT + 10:
            self.__init__()

    def getCoordinates(self):
        return (self.rect.x,self.rect.y)


class DQLAgent:
    def __init__(self):
        # parameter / hyperparameter
        self.state_size = 4 #distance (playerx-m1x),(playery-m1y),(playerx-m2x),(playery-m2y)
        self.action_size = 3 # right, left, stay

        self.gamma = 0.95
        self.learning_rate = 0.001

        self.epsilon = 1  # explore
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

        self.memory = deque(maxlen=1000)

        self.model = self.build_model()

    def build_model(self):
        # neural network for deep q learning
        model = Sequential()
        model.add(Input(shape=(self.state_size,)))
        model.add(Dense(48, activation="relu"))
        model.add(Dense(self.action_size, activation="linear"))
        model.compile(loss="mse", optimizer=Adam(learning_rate=self.learning_rate))
        return model

    def remember(self, state, action, reward, next_state, done):
        # storage
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        # acting explore or exploit
        state = np.array(state)
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        act_values = self.model(state, training=False).numpy()
        return np.argmax(act_values[0])

    def replay(self, batch_size):
        # training
        if len(self.memory) < batch_size:
            return
        minibatch = random.sample(self.memory, batch_size)
        # stack the whole minibatch so Keras is called 3 times instead of 3 * batch_size
        states = np.vstack([s for s, _, _, _, _ in minibatch])
        actions = np.array([a for _, a, _, _, _ in minibatch])
        rewards = np.array([r for _, _, r, _, _ in minibatch], dtype=np.float32)
        next_states = np.vstack([ns for _, _, _, ns, _ in minibatch])
        dones = np.array([d for _, _, _, _, d in minibatch], dtype=bool)

        next_q = self.model(next_states, training=False).numpy()
        targets = np.where(dones, rewards, rewards + self.gamma * np.amax(next_q, axis=1))
        train_target = self.model(states, training=False).numpy()
        train_target[np.arange(batch_size), actions] = targets
        self.model.train_on_batch(states, train_target)

    def adaptiveEGreedy(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


class Env(pygame.sprite.Sprite):
    def __init__(self):
        super().__init__()
        self.all_sprite = pygame.sprite.Group()
        self.enemy = pygame.sprite.Group()
        self.player = Player()
        self.m1 = Enemy()
        self.m2 = Enemy()
        self.all_sprite.add(self.player,self.m1,self.m2)
        self.enemy.add(self.m1,self.m2)

        self.reward = 0
        self.total_reward = 0
        self.done = False
        self.agent = DQLAgent()


    def findDistance(self,a,b):
        d = a - b
        return d

    def step(self,action):
        state_list = []

        #update
        self.player.update(action)
        self.enemy.update()

        # get coordinate
        next_player_state = self.player.getCoordinates()
        next_m1_state = self.m1.getCoordinates()
        next_m2_state = self.m2.getCoordinates()

        # find distance
        state_list.append(self.findDistance(next_player_state[0],next_m1_state[0]))
        state_list.append(self.findDistance(next_player_state[1], next_m1_state[1]))
        state_list.append(self.findDistance(next_player_state[0], next_m2_state[0]))
        state_list.append(self.findDistance(next_player_state[1], next_m2_state[1]))

        return [state_list]

    #reset
    def initialStates(self):
        self.all_sprite = pygame.sprite.Group()
        self.enemy = pygame.sprite.Group()
        self.player = Player()
        self.m1 = Enemy()
        self.m2 = Enemy()
        self.all_sprite.add(self.player, self.m1, self.m2)
        self.enemy.add(self.m1, self.m2)

        self.reward = 0
        self.total_reward = 0
        self.done = False


        state_list = []

        # get coordinate
        player_state = self.player.getCoordinates()
        m1_state = self.m1.getCoordinates()
        m2_state = self.m2.getCoordinates()

        # find distance
        state_list.append(self.findDistance(player_state[0], m1_state[0]))
        state_list.append(self.findDistance(player_state[1], m1_state[1]))
        state_list.append(self.findDistance(player_state[0], m2_state[0]))
        state_list.append(self.findDistance(player_state[1], m2_state[1]))

        return [state_list]


    def run(self):
        # game loop
        state = self.initialStates()
        running = True
        quit_requested = False
        batch_size = 24
        while running:
            self.reward = 2
            # keep loop running at the right speed
            clock.tick(FPS)
            # process input
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    quit_requested = True
            if quit_requested:
                break
            #update
            action = self.agent.act(state)
            next_state = self.step(action)
            self.total_reward += self.reward

            hits = pygame.sprite.spritecollide(self.player, self.enemy, False, pygame.sprite.collide_circle)
            if hits:
                self.reward = -150
                self.total_reward += self.reward
                self.done = True
                running = False
                print("Total reward: ",self.total_reward)

            #storage
            self.agent.remember(state,action,self.reward,next_state,self.done)

            #update state
            state = next_state

            #epsilon greedy
            self.agent.adaptiveEGreedy()

            #training
            self.agent.replay(batch_size)
            # draw / render(show)
            screen.fill(GREEN)
            self.all_sprite.draw(screen)

            # after drawing flip display
            pygame.display.flip()

        pygame.quit()
        return quit_requested


if __name__ == "__main__":
    env = Env()
    liste = []
    t = 0
    while True:
        t += 1
        print("Episodes: ",t)
        liste.append(env.total_reward)

        # initialize pygame and create window
        pygame.init()
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("RL Game")
        clock = pygame.time.Clock()

        if env.run():
            break  # window closed by the user




"""
# initialize pygame and create window
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("RL Game")
clock = pygame.time.Clock()
"""
# sprite
#all_sprite = pygame.sprite.Group()
#enemy = pygame.sprite.Group()
#player = Player()
#m1 = Enemy()
#m2 = Enemy()
#enemy.add(m1,m2)
#all_sprite.add(player,m1,m2)

"""
# game loop
running = True
while running:
    # keep loop running at the right speed
    clock.tick(FPS)

    # process input
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # update
    #all_sprite.update()

    hits = pygame.sprite.spritecollide(player, enemy, False,pygame.sprite.collide_circle)
    if hits:
        running = False
        print("Game Over")

    # draw / render(show)
    screen.fill(GREEN)
    all_sprite.draw(screen)

    # after drawing flip display
    pygame.display.flip()

pygame.quit()
"""
