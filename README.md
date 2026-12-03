# VA - TP1 | Grupo 01 — Perceção LiDAR 3D (Velodyne VLP-16)

Sistema de aquisição, gravação (MCAP) e perceção 3D em tempo real para o **ATLASCAR2** (ROS 2 Jazzy em Docker).

---

## 1. Compilar a Imagem (Build)

Na raiz do repositório:
```bash
docker compose build
```
2. Gravar Dados ao Vivo (ATLASCAR2)
Configurar a interface Ethernet com IP estático 192.168.0.100 (máscara 255.255.255.0) e confirmar ligação ao sensor (192.168.0.203).

Arrancar o driver e o gravador MCAP (os bags ficam guardados em ./data/):

```bash
docker compose --profile sensor --profile gravar up
```
(Opcional: adicionar --profile percecao e --profile foxglove para visualizar em tempo real durante a recolha. Usar Ctrl+C para terminar a gravação).

3. Correr Perceção sobre um Bag Gravado
Para reproduzir um bag em loop, correr o nó de perceção (va_g01) e abrir a ponte para o Foxglove Studio (porta 8765):

```bash
BAG=g01_resultados_20261127_131300 docker compose --profile replay --profile percecao --profile foxglove up
```
Usar RViz2 em vez de (ou em conjunto com) Foxglove (Linux):

```bash
xhost +local:docker
BAG=g01_resultados_20261127_131300 docker compose --profile replay --profile percecao --profile rviz up
```
4. Pausar e Controlar a Reprodução (attach)
Como o docker compose up corre vários serviços em simultâneo, podes ligar o terminal diretamente ao leitor do bag para pausar ou avançar frame a frame:

```Bash
docker compose attach reproduzir
```
- Espaço: Pausar / Retomar reprodução

- Seta Direita (→): Avançar uma mensagem (em pausa)

- Seta Cima / Baixo: Aumentar / Diminuir velocidade em 10%

- Ctrl+P seguido de Ctrl+Q: Sair do attach sem parar o contentor

5. Parar Contentores
```Bash
docker compose down
```
6. Estrutura do Pacote (va_g01)

```Plaintext
src/va_g01/
├── config/
│   └── params.yaml              # Extrínsecos, ROI, dimensões do veículo e limiares
├── va_g01/
│   ├── core/                    # Processamento geométrico (Python/NumPy/Open3D)
│   │   ├── preprocessor.py      # Transformação base_link, ROI, exclusão ego e voxels
│   │   ├── ground.py            # Segmentação do plano do solo (RANSAC)
│   │   ├── road_boundaries.py   # Margens polinomiais, Filtro de Kalman e estados
│   │   ├── obstacles.py         # Clustering DBSCAN, subdivisão e OBBs
│   │   └── parking.py           # Deteção experimental de lugares de estacionamento
│   ├── nodes/
│   │   ├── perception_node.py   # Nó ROS 2 principal (/g01/*)
│   │   └── calibration_ground.py# Calibração extrínseca do plano do solo
│   └── ros_utils/
│       ├── converter.py         # Conversão PointCloud2 / MarkerArray
│       └── tf_publisher.py      # Publicação de transformações estáticas
├── test/
├── package.xml
└── setup.py
```