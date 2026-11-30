# va_g01_v2
*Versão 2 do package de processamento de dados do Lidar 3D (Velodyne)*

Meter offset no replay do bag: (começar aos 45s)
```
OFFSET=45 RATE=0.5 BAG=g01_resultados_20261127_131300 docker compose --profile replay --profile v2 --profile foxglove up
```

Controlar a reprodução do bag:
```
docker compose attach reproduzir
```


## Estrutura de ficheiros do package

```
src/va_g01_v2/
├── config/
│   └── params.yaml             # Fonte de dados imutáveis (TF + limites ROI + Open3D + carro)
├── launch/
│   └── percecao.launch.py      # Arranca o nó com os parâmetros
├── va_g01_v2/
│   ├── core/                   # Lógica pura (NumPy / Open3D, sem ROS)
│   │   ├── preprocessor.py     # Transformação velodyne->base_link, ROI e downsample
│   │   ├── ground.py           # Segmentação de estrada
│   │   ├── obstacles.py        # Clustering DBSCAN e geração de ounding boxes 3D
│   │   ├── curb.py             # Deteção de degrau do passeio
│   │   └── parking.py          # Verificação de espaço livre ao lado direito do carro
│   ├── ros_utils/              # Pontes entre tipos Python e mensagens ROS 2
│   │   ├── tf_publisher.py     # Publica /tf_static a partir do params.yaml
│   │   └── converters.py       # PointCloud2 <-> NumPy e criação de Marker/MarkerArray
│   └── nodes/
│       └── perception_node.py  # Nó ROS 2 que liga tudo (orquestrador)
├── package.xml
└── setup.py
```

## Separação de Responsabilidades (Classes)

|Ficheiro|Classe|O que faz (Entrada → Saída)|
|--------|------|---------------------------|
|preprocessor.py|PointCloudPreprocessor|Recebe (N, 3) em velodyne, aplica rotação/translação para base_link, corta a ROI e faz voxel|
|downsampling.ground.py|GroundSegmenter|Recebe pontos em base_link, corre segment_plane() (Open3D) e devolve (road_pts, non_road_pts, plane_model).|
|obstacles.py|ObstacleDetector|Recebe non_road_pts, corre cluster_dbscan() e devolve uma lista de ObstacleBox (centro, dimensões, nº de pontos).|
|curb.py|CurbDetector|Analisa os pontos baixos perto do chão ($Z \in [0.05, 0.25]\text{ m}$) na lateral e extrai os pontos do rebordo do passeio.|
|parking.py|ParkingSpotEvaluator|Verifica uma caixa com o tamanho do ATLASCAR2 (+ margem) à direita do carro; devolve FREE ou OCCUPIED consoante os obstáculos/passeio lá dentro.|
|converters.py|(funções)|Converte PointCloud2 ↔ np.ndarray e transforma ObstacleBox / estado de estacionamento em MarkerArray para o Foxglove.|
|perception_node.py|PerceptionNode|Subscreve /velodyne_points, passa a nuvem pelas classes acima em sequência e publica os tópicos (/g01/estrada, /g01/obstaculos, /g01/caixas, /g01/estacionamento).|