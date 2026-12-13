# Reinforcement Learning

Deep Q-Learning (DQL) ve Deep Convolutional Q-Learning (DCQL) ile yazılmış pekiştirmeli öğrenme projeleri. Modeller PyTorch ile yazıldı. Sadece `RL_Game.py` Keras kullanıyor.

## Projeler

### `DQL/` — Deep Q-Learning

Ajan, ortamın durumunu sayısal bir vektör olarak görür ve tam bağlantılı bir ağ ile her aksiyonun Q değerini tahmin eder.

| Dosya | Ortam | Açıklama |
|---|---|---|
| `PoleProject.py` | Gymnasium `CartPole-v1` | Arabayı sağa sola iterek çubuğu dengede tutar. |
| `LunarLanderProject.py` | Gymnasium `LunarLander-v3` | Uzay aracını iniş alanına güvenli şekilde indirir. Son 100 bölümün ortalaması 200'ü geçince ortam çözülmüş sayılır. |
| `RL_Game.py` | pygame ile yazılmış oyun | Oyuncu, yukarıdan düşen düşmanlardan sağa/sola kaçmayı öğrenir (Keras). |
| `environment_template.py` | pygame | Yeni bir oyun ortamı yazmak için basit pygame şablonu. |

### `DCQL/` — Deep Convolutional Q-Learning ile Pong

Ajan oyunu ekran görüntüsünden öğrenir. Her kare gri tonlamaya çevrilip 40×40'a küçültülür. Son 4 kare üst üste konup evrişimli bir ağa verilir.

| Dosya | Açıklama |
|---|---|
| `DCQL_Pong.py` | pygame ile Pong ortamı. Sol raket ajan, sağ raket topu takip eden basit bir rakip. |
| `DCQL_Agent.py` | Evrişimli ağ (CNN), deneyim belleği (experience replay) ve epsilon-greedy ajan. |
| `DCQL_TrainAgent.py` | Ajanı 100.000 adım eğitir, modeli ve eğitim grafiğini kaydeder. |
| `DCQL_PlayAgent.py` | Eğitilmiş ajanı oynatır (rastgelelik yok). |

![DCQL Pong eğitim grafiği](DCQL/DCQL_Pong_history.png)

## Kurulum

Python 3.14 ile test edildi.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

> **Not:** Python 3.14'te klasik `pygame` paketi kurulmuyor. Bunun yerine aynı API'yi sunan `pygame-ce` kullanılmalı. `LunarLander` için ayrıca `box2d-py` gerekiyor.

## Çalıştırma

Komutlar proje kök dizininden çalıştırılmalı:

```bash
# DQL
python -m DQL.PoleProject
python -m DQL.LunarLanderProject
python -m DQL.RL_Game
python -m DQL.environment_template

# DCQL Pong
python -m DCQL.DCQL_TrainAgent   # eğitim
python -m DCQL.DCQL_PlayAgent    # eğitilmiş ajanı izle
```

`PoleProject.py` ve `LunarLanderProject.py` varsayılan olarak kayıtlı modeli yükleyip test eder. Yeniden eğitmek için dosyanın sonundaki `#env,agent = run()` satırının başındaki `#` işaretini kaldırın.

## Modeller

Eğitilen modeller kök dizindeki `models/` klasörüne kaydedilir. Bu klasör yoksa eğitim sırasında otomatik oluşturulur. `.pt` dosyaları boyutları nedeniyle repoya eklenmez (`.gitignore`). Bu yüzden repoyu indirdikten sonra test etmeden önce modelleri eğitmeniz gerekir.

```
models/
├── best_model.pt         # CartPole
├── Lunar_model.pt        # LunarLander
└── DCQL_Pong_model.pt    # DCQL Pong
```
