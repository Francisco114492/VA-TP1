# VA - TP1 | Grupo 1 — Velodyne VLP-16

Repositório do Grupo 1 para aquisição, gravação (MCAP) e processamento de dados do LiDAR **Velodyne VLP-16** no âmbito do projeto ATLASCAR2 (ROS 2 Jazzy em Docker).

---

## 1. Instalação

### Linux

1. **Instalar Git e ferramentas básicas:**
   ```bash
   sudo apt update
   sudo apt install -y git curl
   ```

2. **Instalar o Docker Engine e o Docker Compose:**
   ```bash
   curl -fsSL https://get.docker.com | sudo sh
   sudo usermod -aG docker $USER
   ```
   > **Nota:** Depois de correr `usermod`, faz *logout* e *login* (ou reinicia o PC) para poderes usar o comando `docker` sem `sudo`.

3. **Clonar o repositório:**
   ```bash
   # Via SSH (recomendado se tiveres chaves configuradas)
   git clone git@github.com:Francisco114492/VA-TP1.git
   cd VA-TP1

   # Ou via HTTPS
   # git clone https://github.com/Francisco114492/VA-TP1.git
   ```

4. **Construir a imagem Docker:**
   ```bash
   docker compose build
   ```

---

### Windows

> **Atenção:** A ligação física ao Velodyne e a gravação no carro devem ser feitas em **Ubuntu nativo**. O Windows serve apenas para reproduzir ficheiros `.mcap`, visualizar dados e desenvolver código off-line.

1. **Instalar o WSL 2 (Ubuntu):**
   Abre o PowerShell como Administrador e corre:
   ```powershell
   wsl --install
   ```
   Reinicia o computador quando pedido e configura o teu utilizador do Ubuntu no WSL.

2. **Instalar o Docker Desktop:**
   * Descarrega e instala o [Docker Desktop para Windows](https://www.docker.com/products/docker-desktop/).
   * Durante a instalação, garante que a opção **Use WSL 2 instead of Hyper-V** está selecionada.
   * No Docker Desktop, vai a **Settings → Resources → WSL Integration** e ativa a integração com a tua distribuição Ubuntu.

3. **Clonar o repositório e construir a imagem (dentro do terminal Ubuntu/WSL):**
   > **Dica:** Clona o projeto dentro do sistema de ficheiros do WSL (ex.: `~/VA-TP1`) em vez de `/mnt/c/...` para evitar lentidão.
   ```bash
   sudo apt update && sudo apt install -y git
   git clone https://github.com/Francisco114492/VA-TP1.git
   cd VA-TP1
   docker compose build
   ```

4. **Visualização no Windows:**
   * Para abrir ficheiros `.mcap` diretamente sem ROS, instala o [Foxglove Studio](https://foxglove.dev/download).
   * Para correr o `rviz2` a partir do Docker no Windows 11, o **WSLg** trata da interface gráfica automaticamente a partir do terminal Ubuntu/WSL.

---

## 2. Configuração de Rede (Aquisição ao Vivo)

Antes de arrancar o driver com o Velodyne ligado (usar cabo Ethernet direto ou adaptador USB-C/USB 3.0 **Gigabit**):

1. Nas definições de rede (IPv4) da placa Ethernet, define um **IP Manual**:
   * **Endereço IP:** `192.168.0.1`
   * **Máscara de Sub-rede:** `255.255.255.0`
2. Confirma que o PC comunica com o sensor (`192.168.0.203`):
   ```bash
   ping 192.168.0.203
   ```

---

## 3. Comandos para Pôr a Correr

### A. Aquisição em Tempo Real (Com o Velodyne ligado)

1. **Arrancar o driver e o conversor de nuvem de pontos:**
   ```bash
   docker compose up
   ```

2. **Verificar tópicos e frequência (~10 Hz) noutro terminal:**
   ```bash
   docker compose exec driver bash
   ros2 topic list
   ros2 topic hz /velodyne_packets
   ```

---

### B. Gravação de Dados (MCAP)

Com o `docker compose up` a correr noutro terminal:

1. **Iniciar a gravação:**
   ```bash
   docker compose --profile gravar up
   ```
   *(Carrega em `Ctrl+C` quando quiseres terminar a gravação com segurança).*

2. **Inspecionar um bag gravado:**
   Os ficheiros ficam guardados localmente em `./data/` (montados em `/data` dentro do contentor).
   ```bash
   docker compose run --rm driver ros2 bag info /data/<nome_da_pasta_do_bag>
   ```

---

### C. Reprodução Off-line e Visualização no RViz2

Para visualizar um bag gravado sem estares ligado ao sensor:

1. **Autorizar janelas gráficas no Docker (apenas em Linux):**
   ```bash
   xhost +local:docker
   ```

2. **Arrancar o conversor (`pointcloud`) e o `rviz2`:**
   ```bash
   docker compose --profile rviz up pointcloud rviz
   ```

3. **Reproduzir o bag em loop (noutro terminal):**
   ```bash
   docker compose run --rm pointcloud ros2 bag play -l /data/<nome_da_pasta_do_bag>
   ```

4. **Configurar a vista no RViz2:**
   * Em *Global Options*, confirma que **Fixed Frame** está em `velodyne`.
   * Clica em **Add → By topic → `/velodyne_points` → PointCloud2 → OK**.

5. **Revogar permissão gráfica ao terminar (Linux):**
   ```bash
   xhost -local:docker
   ```

---

### D. Parar os Contentores

Para parar e remover os contentores ativos:
```bash
docker compose down
```


src/va_g01/
├── config/
│   └── params.yaml              # Parâmetros (frames_por_volta, limites x/y/z, etc.)
├── va_g01/
│   ├── __init__.py
│   ├── fake_scan.py             # (do modelo — manter para o --profile sim funcionar)
│   ├── scan_to_grid.py          # (do modelo — manter para o --profile sim funcionar)
│   ├── velodyne_node.py         # Nó ROS 2 principal (subscreve, buffer 2-a-2, publica)
│   └── percecao/                # Pasta só com Python/NumPy puro (sem código ROS)
│       ├── __init__.py
│       ├── preproc.py           # Recorte espacial (ROI) e remoção de solo
│       └── obstaculos.py        # Clustering / contornos (para adicionar a seguir)
├── test/
│   └── test_percecao.py         # Testes unitários às funções de percecao/
├── package.xml
└── setup.py                     # Registo do executável velodyne_node




pos lidar:
x: 
y: 
z: 1.695 +/- 0.005 m

pos2 em relaçao centro eixo
x: 1.52 +/- 0.01m
y: 0.36 +/- 0.005m
z: 1.425 +/- 0.005m