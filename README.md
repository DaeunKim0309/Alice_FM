# ALICE TPC 사전학습 스케일링 실험

Mamba2 인코더(NeRF 임베딩, Hilbert H/TH 순서, bunch MAE 사전학습)를 **모델 크기 × 사전학습 데이터 양**으로 늘려 가며
학습합니다. 모든 인코더에 같은 tracking 어댑터를 붙이고, 20k test 이벤트에서 ALICE reco와 비교한 뒤 스케일링 리포트를 만듭니다.
GPU 여러 장에 작업을 자동으로 나눠 돌리며, 중간에 멈춰도 이어서 재개합니다.

| | 내용 |
|---|---|
| 모델 | M3 (d256, d_state 16, 4.9M) · M4 (d512, 32, 19.5M) · M5 (d1024, 64, 77.6M), 모두 12층 (FM4NPP 논문 크기) |
| 사전학습 데이터 | 48k · 192k · 전체(557,459) 이벤트 → 3 × 3 = 9개 셀 |
| 학습 예산 | 모든 셀이 같은 수의 이벤트를 봄: 4 × 557,459 ≈ 2.23M 이벤트 |
| 어댑터 | 모든 셀 동일: adapter_train 앞 32k 이벤트, 8 에포크, prototype 300개, peak LR 3e-4, 정답 = hit 17개 이상인 모든 MC 입자(mc17) |
| 평가 | test 20,000 이벤트 전체, ALICE reco 트랙과 비교 |

---

## 1. 준비물

### 하드웨어
- **GPU**: compute capability 8.0 이상(Ampere 이후: A100, RTX A6000, RTX 6000 Ada, RTX PRO 6000 등).
  bf16과 Mamba2 Triton 커널 때문에 **Turing 세대 Quadro RTX 6000(7.5)은 안 됩니다**.
  GPU 한 장에 작업 하나씩 돌립니다.
- **디스크**
  - 원본 ROOT 파일: 314 GB
  - DATA_DIR: 약 530 GB(alice_full 약 435 GB, alice_full_mc17 약 95 GB). 랜덤 읽기가 많으므로 NVMe SSD를 권장합니다.
  - RUNS_DIR: 약 200 GB
- **CPU / RAM**: 학습 작업마다 data-loader 프로세스 WORKERS(기본 16)개를 씁니다. GPU 4장이면 64개 이상의 코어를 권장합니다.
  RAM은 64 GB 이상을 권장합니다.

### 데이터
`treeout_fm4alice_tpc_*.root` 9,939개 파일(총 843,913 이벤트)이 한 폴더에 있어야 합니다(하위 폴더 X).
어떤 파일의 어떤 이벤트가 어느 split에 들어가는지는 [plan/split_plan.npz](plan/split_plan.npz)에 고정돼 있습니다.

### Python 환경
버전은 [requirements.txt](requirements.txt)에 적혀 있습니다(이전 ALICE 실험에서 쓴 환경: Python 3.10, torch 2.10 + CUDA 13.0).

```bash
conda create -n alice python=3.10 -y && conda activate alice
pip install torch --index-url https://download.pytorch.org/whl/cu130     # 드라이버에 맞는 CUDA 빌드 (cu126, cu128 …)
pip install mamba-ssm causal-conv1d --no-build-isolation                 # torch 설치 후에
pip install einops numpy==1.26.4 scipy scikit-learn matplotlib uproot awkward
```

- `uproot`/`awkward`는 ROOT 파일을 읽을 때만 씁니다. 다른 환경에 있으면 config.sh의 `PYTHON_ROOT`로 지정하세요.
- `matplotlib`이 없으면 리포트의 표는 만들어지지만 그림은 빠집니다. PYTHON과 PYTHON_ROOT 중 matplotlib이 있는 쪽을 자동으로 씁니다.
- FM4NPP 코드(github.com/FM4NPP/PP_collision)는 이 저장소에 포함하지 않습니다. `./run.sh setup`이 고정된 커밋을 받아 옵니다.

---

## 2. 실행 순서

```bash
git clone <이 저장소> alice_tpc_scaling && cd alice_tpc_scaling
cp config.example.sh config.sh       # 경로, Python, GPU 번호를 이 기계에 맞게 수정
./run.sh setup     # FM4NPP 코드 clone(고정 커밋) + C FPS 라이브러리 빌드
./run.sh check     # 패키지, GPU, M5 크기 forward/backward, 원본 파일, 디스크, CPU 점검
./run.sh smoke     # 작은 데이터셋으로 전체 과정 시험 (아래 참고, 수십 분)
./run.sh prepare   # 전체 데이터셋 생성 (아래 참고, 수 시간)
./run.sh start     # 스케일링 실험을 백그라운드로 시작
```

이후에는 아래 명령을 씁니다.

```bash
./run.sh status    # 작업 표(대기/실행/완료/실패), 실행 중 작업의 진행률, GPU 사용량
./run.sh stop      # 깨끗하게 정지: 학습 작업이 last.pt를 저장하고 멈춤(몇 분 걸릴 수 있음)
./run.sh start     # 다시 시작하면 끝난 작업은 건너뛰고 멈춘 작업은 이어서 학습
./run.sh report    # 지금까지 끝난 것으로 리포트 작성(언제든 실행 가능)
```

`start`는 터미널을 닫아도 계속 돕니다(nohup + setsid). 재부팅 뒤에는 `./run.sh start`로 이어서 하면 됩니다.

### config.sh

| 변수 | 뜻 |
|---|---|
| `ALICE_RAW` | 원본 ROOT 파일 폴더 |
| `DATA_DIR` | 준비된 데이터셋을 쓸 폴더 (alice_full, alice_full_mc17, smoke용 alice_mini) |
| `RUNS_DIR` | 실험 결과, 로그, 리포트 폴더 |
| `PYTHON` | torch + mamba-ssm이 있는 python 실행 파일 |
| `PYTHON_ROOT` | uproot가 있는 python (PYTHON과 같아도 됨) |
| `FM4NPP_DIR` | FM4NPP 코드 위치 (기본 third_party/PP_collision) |
| `GPUS` | 사용할 GPU 번호, 예: `"0 1 2 3"` |
| `WORKERS` | 학습 작업 하나당 data-loader 프로세스 수 |
| `PREP_WORKERS` | ROOT 파일을 읽는 프로세스 수 (prepare, ALICE 비교) |
| `TOKENS` | 학습 배치 하나의 hit 수 (기본 128000) |

경로는 절대 경로나 이 저장소 기준 상대 경로 모두 됩니다. `CONFIG=/다른/config.sh ./run.sh ...`로 다른 설정 파일을 쓸 수도 있습니다.

### smoke (먼저 꼭 돌려 보기)
원본에서 5,400 이벤트로 alice_mini를 만들고, 전체 과정을 작게 돌립니다(`RUNS_DIR/smoke`).
과정은 LR sweep → 사전학습 3가지 데이터 양 → 어댑터 → test 추론 → ALICE 비교 → 리포트입니다.
모델은 M3(LR 2개로 sweep 시험)와 M5입니다.
**M5를 실제 TOKENS 크기 배치로 학습하므로**, GPU 메모리가 모자라면 여기서 드러납니다.
숫자 자체는 의미가 없고, 모든 작업이 `done`이면 통과입니다(RTX PRO 6000 한 장에서 약 30분).
smoke는 터미널에서 직접 돌므로 `tmux`/`screen` 안에서 실행하는 것을 권장합니다.

### prepare
1. **extract**: ROOT 파일을 읽어 hit 배열을 씁니다. 원본에서 이벤트별 hit 수가 plan과 다르면 멈춥니다.
2. **codes**: GPU로 Hilbert H/TH 코드를 계산합니다(10.6B hit, GPU 4장에서 약 10분 예상).
3. **mc17**: 어댑터 정답용 뷰를 만듭니다. hit가 17개 이상인 MC 입자만 트랙으로 두고, 데이터는 심볼릭 링크로 공유합니다.
4. **verify**: plan과 대조하고, 저장된 코드를 CPU로 다시 계산해 비교합니다.

단계마다 끝났는지 확인하고 넘어가므로, 중간에 끊겨도 `./run.sh prepare`를 다시 하면 됩니다(끊긴 단계는 처음부터 다시 합니다).

---

## 3. 데이터 split

이전 실험(230k 데이터셋)의 이벤트는 같은 역할 그대로 두고, 쓰지 않았던 파일의 이벤트를 뒤에 붙였습니다.
split끼리는 **ROOT 파일 단위로 겹치지 않습니다**(사전학습 파일 ≠ 어댑터/test 파일).
hit가 64개 미만인 이벤트와, 라벨 split에서 라벨 hit가 하나도 없는 이벤트는 제외했습니다.

| split | 이벤트 | 파일 | 용도 |
|---|---:|---:|---|
| test | 20,000 | 237 | 최종 평가, ALICE 비교 |
| pretrain_val | 5,000 | 61 | 사전학습 검증(Chamfer distance) |
| adapter_val | 5,000 | 60 | 어댑터 검증(ARI) |
| adapter_train | 256,000 | 3,016 | 어댑터 학습(이 실험은 앞 32k만 사용) |
| pretrain | 557,459 | 6,565 | 사전학습 |
| 합계 | 843,459 | 9,939 | hit 10,593,389,281개 |

plan은 [tools/make_plan.py](tools/make_plan.py)로 만들었습니다(seed 20261219). 다시 만들 필요는 없습니다.

---

## 4. 실험 설계

### 작업 흐름
```
sweep_<M>_lr<lr>  ×3  →  lr_<M> (LR 선택)  →  pre_<M>_<48k|192k|all>  →  ada_<M>_<…>  →  eval_<M>_<…>  →  report
```

- **LR sweep**: 모델마다 LR 3개로 pretrain 앞 192k 이벤트를 1 에포크(cosine) 학습합니다.
  pretrain_val Chamfer distance가 가장 낮은 LR을 그 모델의 모든 셀에 씁니다.
  고른 LR이 grid의 끝값이면 `sweep/<M>_chosen.json`과 리포트에 경고가 남습니다.

  | 모델 | LR 후보 |
  |---|---|
  | M3 | 1.5e-4, 3e-4, 6e-4 |
  | M4 | 1e-4, 2e-4, 4e-4 |
  | M5 | 7e-5, 1.4e-4, 2.8e-4 |

- **에포크 수**: `round(예산 / 데이터 양)`

  | 데이터 | 에포크 | 본 이벤트 | 검증 주기 | epoch 체크포인트 |
  |---|---:|---:|---|---|
  | 48k | 46 | 2,208,000 | 4 에포크마다(+마지막) | 6 에포크마다(+마지막) |
  | 192k | 12 | 2,304,000 | 매 에포크 | 2 에포크마다 |
  | 557k (all) | 4 | 2,229,836 | 매 에포크 | 매 에포크 |

  검증은 약 192k 이벤트마다 합니다. 체크포인트는 셀당 최대 8개 + last.pt + best.pt입니다.
  어댑터는 **best.pt**(검증 CD가 가장 낮은 에포크)에서 시작합니다.

- **어댑터, 평가**: 모든 셀이 같은 설정입니다. 평가는 test 20k 전체로 다음을 계산합니다.
  - ARI
  - ALICE 트랙 재현율
  - 찾은 입자 비율(기준 A: purity > 50%이고 hit ≥ 10개 / 기준 B: A에 더해 입자 hit의 50% 넘게 포함)
  - pT·hit 수 구간별 효율, purity, 이벤트당 트랙 수, multiplicity 구간별 성능

- **스케줄러**([src/scheduler.py](src/scheduler.py)):
  - GPU 한 장에 작업 하나씩 배정하고, 남은 체인이 긴 작업(M5)부터 시작합니다.
  - 실패한 작업은 한 번 다시 시도합니다. 그래도 실패하면 그 뒤 작업들은 skipped가 되고, 나머지 셀은 계속 진행합니다.
  - 리포트는 eval이 모두 끝나면 자동으로 만들어집니다.

### 예상 시간
RTX PRO 6000(Blackwell 96 GB) 한 장에서 TOKENS=128k로 측정한 속도 기준입니다(plan/scaling.json의 `estimate_pro6000_hours`).

| | M3 | M4 | M5 |
|---|---:|---:|---:|
| LR sweep (3개 합) | 2.2 h | 3.6 h | 7.6 h |
| 사전학습 셀 1개 | 8.5 h | 14 h | 29 h |
| 어댑터 셀 1개 | 2.2 h | 2.9 h | 6.0 h |

- 평가는 셀당 약 0.6 h입니다. 전체 합계는 약 **208 GPU-시간**이며, PRO 6000 4장이면 약 2.5일입니다.
- RTX 6000 Ada(48 GB)는 이보다 1.5–2배 느릴 것으로 예상하므로 4장에서 4–5일 정도입니다.
- 실제 속도는 `./run.sh status`의 진행률이나 `pretrain/<셀>/history.json`의 `seconds`로 확인하세요.

---

## 5. 출력 구조

```
RUNS_DIR/scaling/
  grid_resolved.json        셀별 에포크·검증·체크포인트 주기, 데이터셋 경로
  state.json, scheduler.log 작업 상태와 시작/종료 기록
  logs/<작업>.log           작업별 전체 로그
  sweep/<M>_lr<lr>/         LR sweep 학습 (history.json)
  sweep/<M>_chosen.json     고른 LR과 근거
  pretrain/<M>_<48k|192k|all>/
      history.json          에포크별 train/val CD, 시간, GPU 최대 메모리
      best.pt last.pt epoch_NNN.pt done.json protocol.json source_snapshot/
  adapter/<셀>/             results.json(test ARI 등), adapter/history.json, 체크포인트
  eval/<셀>/                pred.npz(test 예측), tables.npz(ALICE 비교 표), summary.json
  report/
      report.md             스윕 표, 3×3 행렬(best val CD, test ARI, ALICE 트랙 재현율, primary ≥120 hit 효율), 전체 표 + ALICE 행
      scaling_pretrain.png scaling_downstream.png val_curves.png lr_sweep.png
      report.json           (모든 셀이 끝나기 전에는 report_partial.json)
```

---

## 6. 바꾸고 싶을 때

- **grid**: [plan/scaling.json](plan/scaling.json)의 `models`, `lr_grid`, `pretrain_events`, `budget`, `adapter`를 고칩니다.
  기존 결과와 섞이지 않게 하려면 파일을 복사해 다른 이름으로 만들고, 다른 TAG로 돌리세요.
  start/status/stop/report 모두 같은 변수를 줘야 합니다(config.sh에 적어 둬도 됩니다).
  ```bash
  TAG=mygrid GRID=plan/mygrid.json ./run.sh start
  TAG=mygrid ./run.sh status
  ```
  이미 끝난 작업은 완료 표시 파일(done.json, summary.json 등)로 판단해 건너뜁니다.
- **GPU 메모리**: RTX PRO 6000에서 TOKENS=128k일 때 M5 사전학습의 최대 메모리는 26 GiB였습니다(history.json의 `peak_mem_gib`).
  OOM이 나면 config.sh에서 `TOKENS=64000`처럼 줄입니다.
  배치 크기가 바뀌므로 **처음부터(LR sweep 포함) 같은 TOKENS로** 돌려야 셀끼리 비교할 수 있습니다.
- **CPU가 부족하거나 GPU 사용률이 낮을 때**: `WORKERS`를 조정합니다. 작업마다 WORKERS개의 프로세스가 생깁니다.
- **실패한 작업 다시 하기**: 원인을 고친 뒤 `./run.sh stop` → `./run.sh start`. 완료되지 않은 작업만 다시 돌고, 학습은 last.pt에서 이어집니다.
- **어떤 작업을 처음부터 다시**: 그 작업의 폴더(예: `pretrain/M4_48k`)를 지우고 `./run.sh start`.

---

## 7. 코드 출처와 검증

- `src/`의 학습·평가 코드는 기존 실험 코드(`FM_261109/tpc_mae`, 2026-12-22 M4 실험)를 2026-12-28에 옮겨 온 것입니다.
  바꾼 점은 다음과 같습니다.
  - 경로를 환경 변수로 받습니다.
  - 사전학습/어댑터/test 이벤트 수를 지정할 수 있습니다.
  - 검증·체크포인트 주기를 지정할 수 있습니다.
  - Hilbert 코드를 GPU에서 계산합니다.
  - 평가 요약을 확장했습니다.
- 새로 만든 파일:
  - [src/prepare_data.py](src/prepare_data.py)
  - [src/scheduler.py](src/scheduler.py)
  - [src/eval_run.py](src/eval_run.py)
  - [src/report.py](src/report.py)
  - [src/preflight.py](src/preflight.py)
  - [run.sh](run.sh)
- 데이터 준비 검증: 새 prepare 코드로 만든 미니 데이터셋 5,400 이벤트가 이전 데이터셋(h_th_230k_20261222)과 완전히 같았습니다.
  hit 값, 트랙 id, noise, Hilbert 코드, split, mc17 뷰를 모두 비교했습니다.
- `prepare_data.py verify --reference <이전 데이터셋>`으로 같은 비교를 다시 할 수 있습니다.
