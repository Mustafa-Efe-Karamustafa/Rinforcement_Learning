import sys

import pygame
import torch

from DCQL import agent, MODEL_PATH
from DCQL import pong
from DCQL.train import ProcessGameImage, IMG_HISTORY

pong.FPS = 60   # train.py eğitim için 0 yapıyor; izlerken normal hız


def PlayGame():
    model = agent.TorchModel().to(agent.device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=agent.device))
    model.eval()

    TheGame = pong.PongGame()
    TheGame.InitialDisplay()

    [_, ScreenImage] = TheGame.PlayNextMove(0)
    GameState = ProcessGameImage(ScreenImage).repeat(IMG_HISTORY, 1, 1).unsqueeze(0)

    step = 0
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        # Rastgelelik yok, her zaman en iyi aksiyon
        with torch.no_grad():
            BestAction = torch.argmax(model(GameState.to(agent.device)), 1).item()

        [Score, ScreenImage] = TheGame.PlayNextMove(BestAction)
        NewGameImage = ProcessGameImage(ScreenImage).unsqueeze(0)
        GameState = torch.cat((NewGameImage, GameState[:, :IMG_HISTORY - 1]), dim=1)

        step += 1
        if step % 250 == 0:
            print("Step:", step, " Game score:", TheGame.GScore)


if __name__ == "__main__":
    PlayGame()
