#!/bin/bash
# 为 A1、A2 编译 nccl-tests 和 nvbandwidth，下载 mamf-finder。
# CUDA 编译器与 NCCL 只读复用 setup_h20.py 虚拟环境里的 CUDA 13 包，另建小虚拟环境装 cmake 和 nvml.h。
# 用法：H20_DISK=数据盘挂载点 bash tools/build_a1_a2.sh   （工具装到 ${H20_TOOLS:-$HOME/h20-tools}）
set -euo pipefail
: "${H20_DISK:?请设置 H20_DISK=数据盘挂载点}"
T="${H20_TOOLS:-$HOME/h20-tools}"
NV="$H20_DISK/h20-bench-$(id -u)/venv/lib/python3.11/site-packages/nvidia"
S=$T/shim
[ -d "$NV/cu13" ] && [ -d "$NV/nccl" ] || { echo "未找到 $NV/cu13 或 $NV/nccl，请先完成 setup_h20.py install"; exit 1; }
mkdir -p $T/bin $T/src $S/cuda/lib64 $S/cudainc $S/nccl/lib
[ -x $T/venv/bin/cmake ] || { python3 -m venv $T/venv && $T/venv/bin/pip install -q cmake==4.5.1 nvidia-nvml-dev==13.2.86; }
for f in "$NV"/cu13/include/*; do ln -sfn "$f" $S/cudainc/; done
ln -sfn "$(ls $T/venv/lib/python3*/site-packages/nvidia/cu13/include/nvml.h)" $S/cudainc/nvml.h
ln -sfn "$NV/cu13/bin" $S/cuda/bin; ln -sfn "$NV/cu13/nvvm" $S/cuda/nvvm; ln -sfn $S/cudainc $S/cuda/include; ln -sfn lib64 $S/cuda/lib
for f in libcudart.so.13 libcudart_static.a libcudadevrt.a; do ln -sfn "$NV/cu13/lib/$f" $S/cuda/lib64/$f; done
ln -sfn libcudart.so.13 $S/cuda/lib64/libcudart.so
ln -sfn "$NV/nccl/include" $S/nccl/include; ln -sfn "$NV/nccl/lib/libnccl.so.2" $S/nccl/lib/libnccl.so.2; ln -sfn libnccl.so.2 $S/nccl/lib/libnccl.so
for l in libcuda.so libnvidia-ml.so; do
  real=$(ldconfig -p | awk -v n=$l.1 '$1==n {print $NF; exit}')
  [ -n "$real" ] || { echo "ldconfig 中找不到 $l.1，请检查 NVIDIA 驱动"; exit 1; }
  ln -sfn "$real" $S/cuda/lib64/$l
done
fetch() { [ -d "$T/src/$1/.git" ] || { git init -q "$T/src/$1" && git -C "$T/src/$1" fetch -q --depth 1 "https://github.com/$2" "$3" && git -C "$T/src/$1" checkout -q FETCH_HEAD; }; }
fetch nccl-tests NVIDIA/nccl-tests 2aba2b06a8a90ef2d2c57daf5672c37889182b9c
fetch nvbandwidth NVIDIA/nvbandwidth 96b7eede230ed274be8ece738234d464c2a79d4b
fetch argparse p-ranav/argparse 3eda91b2e1ce7d569f84ba295507c4cd8fd96910
echo "编译 nccl-tests"
make -C $T/src/nccl-tests -j16 MPI=0 CUDA_HOME=$S/cuda NCCL_HOME=$S/nccl NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90" src.build > $T/nccl-tests-build.log 2>&1 || { tail -30 $T/nccl-tests-build.log; exit 1; }
printf '#!/bin/sh\nLD_LIBRARY_PATH=%s:%s${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} exec %s "$@"\n' $S/cuda/lib64 $S/nccl/lib $T/src/nccl-tests/build/all_reduce_perf > $T/bin/all_reduce_perf
echo "编译 nvbandwidth"
{ $T/venv/bin/cmake -S $T/src/nvbandwidth -B $T/src/nvbandwidth/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$S/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=90 -DFETCHCONTENT_SOURCE_DIR_ARGPARSE=$T/src/argparse -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DCMAKE_EXE_LINKER_FLAGS="-L$S/cuda/lib64 ${EXTRA_LDFLAGS:-}" && $T/venv/bin/cmake --build $T/src/nvbandwidth/build -j16; } > $T/nvbandwidth-build.log 2>&1 || { tail -30 $T/nvbandwidth-build.log; exit 1; }
printf '#!/bin/sh\nLD_LIBRARY_PATH=%s${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} exec %s "$@"\n' $S/cuda/lib64 $T/src/nvbandwidth/build/nvbandwidth > $T/bin/nvbandwidth
chmod 755 $T/bin/all_reduce_perf $T/bin/nvbandwidth
curl -fsSL -o $T/mamf-finder.py https://raw.githubusercontent.com/stas00/ml-engineering/745145b8f9d8e00ba0789edbfaea1558a13c6bbe/compute/accelerator/benchmarks/mamf-finder.py
echo "f2584a9a360d45591c7a13e1f82eda9e8863f1779c04e6f70d1ed5655ee24e6e  $T/mamf-finder.py" | sha256sum -c -
echo "完成。运行 A1、A2："
echo "PATH=$T/bin:\$PATH MAMF_PATH=$T/mamf-finder.py python3 -I -B -S setup_h20.py run --only A1 A2 --out results-hw --timeout 3600"
