# Dual A770 · NemoChonk · SYCL과 InferZero 비교

2026-12-27 KST · Lenovo ThinkStation P620 · Ubuntu 26.04.1 LTS · Intel Arc A770 16 GiB × 2 · xe · Intel OpenCL 26.44.40734.8

**이 설정에서는 SYCL을 유지하는 편이 유리했다.** InferZero는 2K 재측정에서 디코딩이 10.30% 빨랐으나 프리필 시간이 1.24초 늘어 96토큰 응답의 합산 시간은 0.98초 더 길었다. 62K에서는 두 단계 모두 SYCL이 빨랐다.

[시간·출력 해시·GPU별 커널 제출 횟수](../benchmarks/2026-12-27-inferzero.json) · [CSV](../benchmarks/2026-12-27-inferzero.csv) · [직전 SYCL 개선 결과](2026-12-27-sycl-abc.md) · [측정 도구](../tools/nemochonk_replay.py)

## 속도와 출력

단위는 tok/s다. 변화율은 이 시험 직전에 다시 측정한 SYCL에 대한 InferZero의 차이다. 양쪽 모두 같은 두 입력을 2K, 2K, 62K 순서로 처리했다. 각 행은 한 번의 실행이다.

| 입력 | SYCL 프리필 | InferZero 프리필 | 변화 | SYCL 디코딩 | InferZero 디코딩 | 변화 | 출력 ID 일치 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2K 첫 요청 | 873.82 | 389.02 | -55.48% | 34.31 | 33.38 | -2.72% | 96/96 |
| 2K 재측정 | 876.61 | 572.38 | -34.71% | 34.29 | 37.83 | +10.30% | 96/96 |
| 62K | 720.24 | 321.05 | -55.43% | 30.12 | 28.29 | -6.10% | 256/256 |

| 입력과 출력 | SYCL 프리필 + 디코딩 | InferZero 프리필 + 디코딩 |
|---|---:|---:|
| 2,048 → 96, 재측정 | 2.34 + 2.77 = **5.11초** | 3.58 + 2.51 = **6.09초** |
| 63,488 → 256 | 88.15 + 8.46 = **96.61초** | 197.75 + 9.01 ≈ **206.77초** |

- 같은 GGUF 파일 `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf`를 사용했다. 파일 크기는 28,141,301,344바이트다. SHA-256은 `b989bc6f1353aae89e4678e8c46031fb3d699c4a245674e8d875a4c1f46b7906`이다.
- 동일한 토큰 ID를 직접 입력했다. 64K는 65,536토큰의 문맥 한도다. 레이어 분할은 1대1, 프리필 단위는 2,048, 동시 요청은 1이다. 종료 토큰도 고정 길이까지 계속 생성했다. 첫 토큰은 프리필에 포함하고 디코딩은 나머지 95개 또는 255개를 기준으로 계산했다. 합산 시간은 반올림 전의 두 구간을 더한 값이다. 로딩과 네트워크 지연은 제외했다.
- SYCL은 기존 운영 빌드에서 서버가 반환한 시간을 사용했다. 온도 0, 시드 42, 프롬프트 캐시 재사용 0, 논리 배치 4,096, 조건부 n-gram 추측과 P2P를 유지했다. 추측 토큰은 2K에서 59개 중 51개, 62K에서 112개 중 112개를 채택했다.
- [InferZero 원본 커밋](https://github.com/rizagp/inferzero/tree/e72ca2d798445ccbda262c741961f2dca8734007)은 NemoChonk 레이어 분할을 지원한다. `--mode precise`, MTP 미사용, greedy로 실행했다. 이 모드에서 NemoChonk는 내부적으로 balanced와 동일한 연산 형식을 사용한다. 실행 파일 내부의 경과 시간을 쟀다. 추측 디코딩과 계측 위치의 차이가 있으므로 두 운영 방식의 비교로 해석해야 한다.
- 두 입력의 생성 토큰 ID가 순서까지 일치했다. 62K는 반복형 입력이다. 일반 대화 품질, BF16 원본과의 일치율, 다양한 입력의 평균 처리량은 평가하지 않았다.

## GPU와 초기화

InferZero는 GPU 1에서 0~19층, GPU 0에서 20~39층을 실행했다. 엔진이 할당한 메모리는 카드당 14.96 GiB였다. 전문가 가중치의 VRAM 캐시는 각 구간에서 11.71/11.81 GiB와 11.32/12.38 GiB였다. 62K 프리필에서 GPU 0과 1의 커널 제출은 각각 40,032회, 38,621회였다. 디코딩은 각각 123,420회, 122,910회였다.

[파이프라인 조건](https://github.com/rizagp/inferzero/blob/e72ca2d798445ccbda262c741961f2dca8734007/zero/mgpu/engine_pp.h#L570-L591)에 따르면 전문가 일부만 GPU에 올라간 현재 구성은 두 카드의 프리필을 겹쳐 처리할 수 없다. 장문 입력 중 GPU별 연산 카운터도 순차적으로 증가했다. RAM에서 복사하는 비용은 따로 측정하지 않았으므로 속도 차이에서 차지하는 비율은 알 수 없다.

최초 설치 직후 일반 CLI 시험에는 전문가 파일 생성 약 23초와 커널 준비가 있었다. 그 상태에서 첫 2K 프리필은 43.7 tok/s, 디코딩은 1.94 tok/s였고 디코딩 한 단계의 중앙값은 26.5ms였다. 이 예비 시험은 실행 방식과 준비 상태가 달라 위 비교에서 제외했다. 새 실행 파일의 첫 요청과 재측정도 분리했다.

## 재현 절차

두 엔진에서 **동일한 토큰 ID**를 사용한다. `mid.csv`와 `long.csv`는 텍스트 헤더 없이 각 한 줄에 2,048개와 63,488개의 10진 토큰 ID를 쉼표로 구분한다. 실험에 사용한 토큰과 출력 원문은 게시하지 않았다. 다른 입력에서는 속도와 일치율이 달라질 수 있다.

Ubuntu에서 Intel Level Zero 및 OpenCL 런타임과 빌드 도구가 갖춰진 환경을 사용한다. `REPORT`는 이 저장소의 절대 경로이고, `MODEL`은 로컬 GGUF 파일의 절대 경로다. 별도 작업 폴더에서 다음을 실행한다.

```sh
set -eu
umask 077
git clone https://github.com/rizagp/inferzero.git iz-replay
git -C iz-replay checkout --detach e72ca2d798445ccbda262c741961f2dca8734007
git -C iz-replay apply --check "$REPORT/patches/inferzero-fixed-replay.patch"
git -C iz-replay apply "$REPORT/patches/inferzero-fixed-replay.patch"
(cd iz-replay && bash build.sh runz && bash build.sh serverz)
```

기존 설정의 SYCL 서버가 로컬 8080에서 대기 중일 때 첫 명령을 실행한다. 슬롯 하나를 사용하고 토큰 반환과 `/slots`를 지원해야 한다. 기존 서버의 포트가 다르면 `--port`를 바꾼다. 두 번째 블록은 SYCL 측정이 끝나고 두 GPU의 메모리를 비운 뒤 실행한다. 측정 도구는 서비스를 종료하거나 시작하지 않는다.

```sh
python3 "$REPORT/tools/nemochonk_replay.py" baseline mid.csv long.csv ref.json --port 8080
```

```sh
set -eu
umask 077
RUN_DIR="$PWD"
(cd iz-replay && ARC_LAUNCH_STATS=1 IZ_LONG_CSV="$RUN_DIR/long.csv" \
  bin/runz "$MODEL" --tokens-file "$RUN_DIR/mid.csv" --n 96 \
  --gpus 2 --split layer --tensor-split 1,1 --ctx 65536 --chunk 2048 --mode precise \
  >"$RUN_DIR/run.log" 2>&1)
python3 "$REPORT/tools/nemochonk_replay.py" compare mid.csv long.csv ref.json --log run.log >summary.json
```

입력 파일은 두 실행 사이에 바꾸지 않는다. 이 도구는 비교 시점의 입력 파일과 SYCL 측정 당시의 해시를 대조한다. InferZero의 실행 로그에는 토큰 개수와 연산 제출 횟수가 기록된다. 원본과 로그는 외부에 공유하지 않는다. 결과 파일의 해시는 공백 없는 JSON 정수 배열을 SHA-256으로 계산했다.

[시험용 패치](../patches/inferzero-fixed-replay.patch)는 `zero/runz.cpp`에 `IZ_LONG_CSV`를 설정한 경우에만 동작하는 경로를 추가했다. 일반 CLI의 EOS 조기 종료와 마지막 추가 연산을 피하고, 한 번 로드한 뒤 매 요청의 문맥을 초기화한다. GPU 양쪽 모두 프리필과 디코딩 단계에서 커널을 제출했는지 확인한다. 원본 엔진과 가중치는 변경하지 않았다.

[InferZero 라이선스](../third_party/inferzero/LICENSE) · [고지](../third_party/inferzero/NOTICE) · [llama.cpp 라이선스](../third_party/llama.cpp/LICENSE)
