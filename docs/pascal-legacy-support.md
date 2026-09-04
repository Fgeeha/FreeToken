# Оценка legacy-поддержки Pascal (SM 6.1)

Дата оценки: 2026-09-04. Область - Linux x86_64 и потребительская GTX 1080 Ti
(Pascal, compute capability 6.1). Это исследование не меняет исполняемый код.

## Вывод

Поддержка GTX 1080 Ti не является добавлением одного `-gencode` или снятием
проверки версии. Текущий стек FreeToken зафиксирован на PyTorch 2.11, CUDA 13 и
Triton 3.6; для него Pascal исключен уже на уровне готовых бинарников и
инструментария. CUDA 13 прекратила offline-компиляцию и библиотечную поддержку
Maxwell, Pascal и Volta. [NVIDIA CUDA 13.0 release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html#deprecated-architectures)

Со стенда переданы результаты фактической проверки: GTX 1080 Ti,
compute capability `(6, 1)`, driver `580.173.02`; установленный
`torch 2.11.0+cu130` не содержит `sm_61`, и даже
`torch.zeros(..., device="cuda")` завершается `no kernel image is available`.
Это ожидаемо: cubin исполняется только на совместимой архитектуре, а бинарная
совместимость не идет назад к более ранней compute capability. [NVIDIA CUDA
C++ programming guide](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#binary-compatibility)

Рекомендация: **go только для ограниченного экспериментального extra с
честным best-effort контрактом**, если есть владелец стенда и заранее выбран
маленький FP16-модельный набор. Для fully supported release - **no-go сейчас**:
оценка велика, а поддерживаемый Triton не покрывает требуемую архитектуру.

## Доказательства по стеку

| Слой | Текущее состояние | Последствие для SM 6.1 |
| --- | --- | --- |
| CUDA | Проект требует CUDA major, совпадающий с torch; default - cu130. CUDA 13 не компилирует Pascal. | Нужны отдельные toolkit 12.x и образ/venv; CUDA 13 нельзя оставить. |
| PyTorch | `pyproject.toml` и isolated build требуют `torch>=2.11,<2.12`, привязанный к индексу cu130. Стенд показал отсутствие `sm_61` в этом wheel. | Нужен отдельный wheel, реально содержащий `sm_61`, а не только другой `TORCH_CUDA_ARCH_LIST` для extension. |
| Triton | Core runtime фиксирует `triton==3.6.0`; FreeToken содержит 48 Triton Python source files. Upstream Triton declares NVIDIA CC 8.0+ in its compatibility list. [upstream README](https://github.com/triton-lang/triton#compatibility) | Основной attention и MoE путь нельзя считать запускаемым на Pascal. Нужны pin/fork старого Triton и отказ от неподдерживаемых kernels либо их переписывание. |
| Native packages | Extras тянут cu13 FlashInfer и `sglang-kernel==0.4.5`; kernel cache маркируется CUDA major. | Не включать в legacy extra, пока каждый пакет не доказал SM 6.1 cubin и ABI с выбранным torch. |
| Собственные extensions | `setup.py` собирает три `CppExtension`, два связывает `cudart`; `_toolchain.py` отвергает несовпадение CUDA major. В дереве 24 C++/CUDA header/source files. | C++ extensions нужно пересобрать в legacy окружении. Если добавятся CUDA translation units, задавать `TORCH_CUDA_ARCH_LIST=6.1`/`-gencode ...sm_61`; сам этот флаг не исправит torch или Triton. PyTorch документирует такое преобразование для extension. [cpp_extension.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/cpp_extension.py) |
| Математика и форматы | Код во многих путях использует BF16, FP8/FP4 и Tensor Core-oriented kernels; e4m3 native допускается лишь с CC >= 8.9. | Legacy scope должен быть FP16/FP32. BF16, FP8, FP4, NVFP4/MXFP8, FlashAttention и accelerated MoE исключаются до отдельной реализации и тестов. |

CUDA 12.6 еще поддерживает `sm_60`, `sm_61`, `sm_62` в nvcc, поэтому
разумная база - CUDA 12.6, а не обязательный откат до CUDA 11.8. [NVCC 12.6
documentation](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-compiler-driver-nvcc/index.html)
Для Pascal NVIDIA также требует proprietary driver, а не `nvidia-open`.
[CUDA 12.6 release notes](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-toolkit-release-notes/index.html)

## Что именно придется менять

### 1. Отдельная разрешаемая среда и упаковка

- Добавить extra, например `legacy-pascal`, с отдельными constraints для
  Python, CUDA 12.6-compatible torch и проверенного Triton fork/pin. Не менять
  основной dependency contract и не смешивать wheel cu130 с legacy wheel.
- Изменить `pyproject.toml`, `install.sh`, build-isolation requirements и
  `freetoken-kernel-cache/pyproject.toml`: сейчас все четыре точки предполагают
  `torch 2.11`/cu130.
- Создать отдельный Containerfile/CI matrix lane, build and smoke-test на
  физической SM 6.1 GPU. CPU CI не докажет cubin, JIT или memory limits.
- Отключить `fi`, `sgl` и kernel-cache до появления package-level compatibility
  evidence; разделить cache directory/version tags по CUDA, torch, Triton и CC.

### 2. Явный профиль возможностей в рантайме

- Ввести один capability profile на основе CC, чтобы до загрузки весов
  отсекать форматы и backends: FP16 dense only, `attention_backend=triton`
  только после kernel-аудита либо fallback attention; no CUDA graph initially;
  no FP8/FP4/BF16, FlashInfer, FA, TRT generation kernels, SGL kernel, Marlin.
- Проверить все нынешние прямые gates в `utils/arch.py`, `engine/engine.py`,
  `engine/sample.py`, `attention/fa.py`, `attention/m3_sparse.py`,
  `moe/nvfp4_backends.py` и `kernel/triton/*`. Сейчас это частичные gates для
  SM90/SM100, а не целостный legacy contract.
- Подавать понятную ошибку для неразрешенного checkpoint/quantization, не
  допускать падения при первом Triton launch.

### 3. Triton kernels - основной риск

FreeToken выбирает Triton как fallback для FULL attention и использует Triton
в paged/decode attention, MoE, normalization, activation и loaders. Например,
`decode_paged_attention` запускает двухстадийные kernels с `num_warps=4`, а
`fused_moe_kernel_triton` вызывает fused kernel с `tl.bfloat16`/`tl.float16`.
Это значит, что успешный import не доказывает launch или численную корректность.

Upstream Pascal work в Triton был помечен как неофициальный: `tl.dot()` и
atomic RMW были пропущены, shared memory >=64 KiB отвергалась, а часть тестов
оставалась failing. [upstream Triton PR #827](https://github.com/triton-lang/triton/pull/827)
Тот эксперимент сделан на P100 (SM 6.0), поэтому для GTX 1080 Ti (SM 6.1) это
направляющее, а не достаточное доказательство. Требуется:

- статически классифицировать все 48 Triton modules: `tl.dot`, atomics,
  BF16/FP8/FP4, shared-memory footprint, warp/stage assumptions;
- для каждого допустимого FP16 kernel сделать SM 6.1 compile/launch/correctness
  test against torch reference;
- переписать или исключить kernels с `tl.dot`, неподдерживаемыми atomics и
  shared memory >=64 KiB; fallback может быть простым torch implementation,
  но его latency и VRAM надо измерять;
- сохранить отдельные autotune configs для SM 6.1: текущие tile choices были
  выбраны для современных карт и могут превышать лимиты Pascal.

### 4. Модели, веса и тесты

- Начать только с FP16 dense checkpoint, который помещается в 11 GiB вместе с
  KV cache. MoE/offload, long context и новые quantized checkpoints - отдельные
  этапы, не initial acceptance criterion.
- Добавить markers/skip reasons и параметризированные tests для capability
  profile. Сейчас в репозитории 103 test files, из них 13 kernel test files;
  нужны smoke, decode, prefill, streaming API, cache eviction, OOM boundary,
  load/unload и numerical tests на реальном SM 6.1.
- Для каждого принятого пути сравнивать logits/токены с выбранным torch
  reference и измерять TTFT/tokens/s/VRAM. Никакие результаты производительности
  здесь не заявляются: стенд не мог выполнить базовую torch allocation.

## Варианты по возрастанию обязательств

| Вариант | Contract | Трудоемкость | Риски | Решение |
| --- | --- | ---: | --- | --- |
| 0. Не поддерживать | Ранняя диагностическая ошибка с указанием минимального стека. | 1-2 engineer-days | Низкие | Предпочтительно, если нужен стабильный продукт. |
| 1. Best-effort `legacy-pascal` | Отдельный install/container, 1-2 FP16 dense checkpoints, no extras, no perf SLO, feature-gated. | 20-35 engineer-days | Высокие: Triton fork и fallback kernels; низкая скорость на GTX 1080 Ti. | Единственный разумный следующий эксперимент. |
| 2. Fully supported legacy release | Документированный compatibility matrix, release wheels/images, CI and hardware regression lane, supported models/formats, fixes and security/dependency maintenance. | 80-140 engineer-days initial + 0.2-0.5 FTE maintenance | Очень высокие: отдельная dependency line, Triton ownership, model/format matrix, scarce hardware. | No-go до подтверждения ценности вариантом 1. |

Оценки - календарно не гарантируются. Они предполагают одного инженера с
постоянным доступом к GTX 1080 Ti, право менять packaging/CI, один заранее
доступный FP16 checkpoint и отсутствие новых upstream ABI blockers. Каждый
непереписываемый Triton path или необходимость собственного PyTorch build
увеличивает вариант 1 примерно на 5-10 engineer-days.

## Предлагаемые ворота для варианта 1

1. **Feasibility, 3-5 days:** собрать isolated CUDA 12.6 environment; проверить
   `torch.cuda.get_arch_list()` содержит `sm_61`; выполнить allocation, GEMM,
   extension build and import. Если для выбранного torch wheel нельзя получить
   `sm_61`, остановиться, не собирать FreeToken поверх несовместимого runtime.
2. **Kernel audit, 5-8 days:** compile/launch inventory Triton kernels на
   стенде, выбрать допустимый FP16 attention/decode route и зафиксировать
   отказы.
3. **Minimum vertical slice, 7-12 days:** package profile, early validation,
   один model load, prefill/decode/streaming, correctness and OOM tests.
4. **Hardening, 5-10 days:** reproducible container, hardware CI/manual
   gate, failure messages, benchmark report и acceptance review.

Остановочные критерии: нет published/locally built torch wheel с `sm_61`;
выбранный Triton cannot compile the minimum attention/decode path without a
large fork; или FP16 model+KV cache не помещается в 11 GiB при приемлемом
контексте. В этих случаях возвращаемся к варианту 0, а не расширяем scope
непроверенными fallback paths.

## Проверяемые первичные источники

- [NVIDIA CUDA 13.0: прекращение Pascal offline compilation и library support](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html#deprecated-architectures)
- [NVIDIA CUDA 12.6 NVCC: Pascal `sm_60`, `sm_61`, `sm_62`](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-compiler-driver-nvcc/index.html)
- [NVIDIA CUDA binary compatibility](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#binary-compatibility)
- [NVIDIA CUDA 12.6: driver and Pascal proprietary-driver note](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-toolkit-release-notes/index.html)
- [PyTorch release compatibility and CUDA architecture matrix](https://github.com/pytorch/pytorch/blob/v2.11.0/RELEASE.md)
- [PyTorch extension architecture flags](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/utils/cpp_extension.py)
- [Triton upstream compatibility](https://github.com/triton-lang/triton#compatibility)
- [Triton upstream Pascal technical limitations](https://github.com/triton-lang/triton/pull/827)

## Локально просмотренные точки

`pyproject.toml`, `setup.py`, `python/freetoken/kernel/_toolchain.py`,
`freetoken-kernel-cache/pyproject.toml`, `freetoken-kernel-cache/build_backend.py`,
`python/freetoken/utils/arch.py`, `python/freetoken/engine/engine.py`,
`python/freetoken/kernel/triton/attention.py`,
`python/freetoken/kernel/moe_impl.py`,
`python/freetoken/kernel/triton/e4m3_compat.py`, `tests/`.
