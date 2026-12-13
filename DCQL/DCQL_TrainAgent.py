from DCQL import DCQL_Agent, MODEL_PATH, HISTORY_PLOT_PATH
from DCQL import DCQL_Pong
import numpy as np
import torch

from torchvision.transforms import v2 as transforms
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt


TOTAL_TrainTime = 100000

IMG_HEIGHT = 40
IMG_WIDTH = 40
IMG_HISTORY = 4

DCQL_Pong.FPS = 0   # eğitimde kare hızı sınırı olmasın (clock.tick(0) beklemez)


def RescaleIntensity(img):
    # skimage.exposure.rescale_intensity(out_range=(0,255)) / 128 karşılığı
    img_min, img_max = img.min(), img.max()
    img = (img - img_min) / (img_max - img_min + 1e-8) * 255
    return img / 128


ProcessTransform = transforms.Compose([
    transforms.ToImage(),                               # (H,W,C) numpy -> (C,H,W) tensor
    transforms.ToDtype(torch.float32, scale=True),      # uint8 [0,255] -> float [0,1]
    transforms.Grayscale(num_output_channels=1),        # rgb2gray -> (1,H,W)
    transforms.Lambda(lambda img: img[:, 0:400, 0:400]),  # skor alanını kes (oyun alanı 400x400)
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH), antialias=True),
    transforms.Lambda(RescaleIntensity),
])


def ProcessGameImage(RawImage):
    # pygame.surfarray.array3d (W,H,C) döndürür; transforms (H,W,C) bekler
    RawImage = np.transpose(RawImage, (1, 0, 2))

    ReducedImage = ProcessTransform(RawImage)   # (1, IMG_HEIGHT, IMG_WIDTH)

    return ReducedImage

def TrainExperiment():
    TrainHistory = []

    TheGame = DCQL_Pong.PongGame()
    TheGame.InitialDisplay()

    TheAgent = DCQL_Agent.Agent()

    BestAction = 0
    [InitialScore, InitialScreenImage] = TheGame.PlayNextMove(BestAction)
    InitialGameImage = ProcessGameImage(InitialScreenImage)     # (1, 40, 40)

    # Başlangıçta aynı kareyi IMG_HISTORY kez üst üste koy -> (1, 4, 40, 40)
    GameState = InitialGameImage.repeat(IMG_HISTORY, 1, 1).unsqueeze(0)

    for i in range(TOTAL_TrainTime):
        with torch.no_grad():
            BestAction = TheAgent.FindBestAction(GameState)

        [ReturnScore, NewScreenImage] = TheGame.PlayNextMove(BestAction)
        NewGameImage = ProcessGameImage(NewScreenImage).unsqueeze(0)    # (1, 1, 40, 40)

        # En yeni kareyi başa ekle, en eski kareyi at
        NextState = torch.cat((NewGameImage, GameState[:, :IMG_HISTORY - 1]), dim=1)

        TheAgent.CaptureSample((GameState, BestAction, ReturnScore, NextState))
        TheAgent.Process()

        GameState = NextState

        if i % 250 == 0:
            print("Train time:", i, " Game score:", TheGame.GScore, " Epsilon:", TheAgent.epsilon)
            TrainHistory.append(TheGame.GScore)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    torch.save(TheAgent.model.state_dict(), MODEL_PATH)

    plt.plot(np.arange(len(TrainHistory)) * 250, TrainHistory)
    plt.xlabel("Train time")
    plt.ylabel("Game score")
    plt.savefig(HISTORY_PLOT_PATH)
    plt.show()


if __name__ == "__main__":
    TrainExperiment()
