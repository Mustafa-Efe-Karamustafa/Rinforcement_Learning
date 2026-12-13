import sys

import pygame
import torch

from DCQL import DCQL_Agent, MODEL_PATH
from DCQL import DCQL_Pong
from DCQL.DCQL_TrainAgent import ProcessGameImage, IMG_HISTORY

DCQL_Pong.FPS = 60   # DCQL_TrainAgent eğitim için 0 yapıyor; izlerken normal hız


def PlayGame():
    model = DCQL_Agent.TorchModel().to(DCQL_Agent.device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DCQL_Agent.device))
    model.eval()

    TheGame = DCQL_Pong.PongGame()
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
            BestAction = torch.argmax(model(GameState.to(DCQL_Agent.device)), 1).item()

        [Score, ScreenImage] = TheGame.PlayNextMove(BestAction)
        NewGameImage = ProcessGameImage(ScreenImage).unsqueeze(0)
        GameState = torch.cat((NewGameImage, GameState[:, :IMG_HISTORY - 1]), dim=1)

        step += 1
        if step % 250 == 0:
            print("Step:", step, " Game score:", TheGame.GScore)


if __name__ == "__main__":
    PlayGame()
