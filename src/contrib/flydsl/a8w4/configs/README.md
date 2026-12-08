# configs：a8w4 调优表

`a8w4_moe_tuned.csv` 是 `a8w4_moe` / `a8w4_moe_dyn` 选配置时查的表，由 `tune.py` 生成。查表和计时的机制见上级 README 第 6 节；本文件记录表里有什么，以及生成它的命令。

## 格式

列：`model_dim, inter_dim, experts, experts_global, topk, routing, act, num_tokens, config, us, cos`

- **key**：`(model_dim, inter_dim, experts, experts_global, topk, routing, act)`。其中 `experts` 是本卡的专家数，`experts_global` 是全局专家数。
- **每个 token 点保存全部候选**，不只保存最快的那个：
  - `us` 是各轮的中位数（冷 cache，不计 host 开销，见 `ref.time_cold`）；
  - `cos` 是各轮与 fp32 参考之间最大的 cos 差；
  - cos ≥ 5e-3 或运行失败的候选不写入。
- **查表**：
  - 只用调用时那个 `act` 的行；
  - 如果该 shape 没有这个 act 的行，就用同 shape 的 silu 行；
  - 没有 `act` 列的旧表一律当作 silu。
- **行的顺序**：按 (shape, routing, act, num_tokens, us) 排序，每次 `merge` 都会重新排。

## 当前内容

| case（`tune.py` 的 `CASES`） | shape H/I/E/E_global/topk | act | 点数 | 行数 |
|---|---|---|---:|---:|
| `mimo-v2.6-flash-tp8` | 4096/256/256/256/8 | silu | 35 | 385 |
| `mimo-v2.6-flash-tp8` | 4096/256/256/256/8 | situv2 | 35 | 385 |
| `mimo-v2.6-flash-tp4` | 4096/512/256/256/8 | silu | 35 | 280 |
| `mimo-v2.6-flash-ep8` | 4096/2048/32/256/8 | silu | 35 | 475 |
| `mimo-v2.6-flash-ep8` | 4096/2048/32/256/8 | situv2 | 35 | 475 |
| `kimi-k3.1-pro-tp8` | 3584/384/896/896/16 | situv2 | 37 | 222 |

- 共 2222 行，routing 都是 uniform。
- token 点为 1, 2, 3, 4, 6, 8, 12, … , 24576, 32768（`tune.TOKENS`）。Kimi 的行多 5、7 两个点：8 路并发 decode 时 batch 为 1–8，每一种大小都有自己的点。
- TP4 没有 situv2 行，所以 TP4 上的 situv2 调用用的是 silu 行。
- Kimi 没有 silu 行（模型只用 SiTUv2）。

**silu 行**：初版（pyhip d31efa0）用同一个 tuner 生成。当时 CSV 还没有 act 列，加列时用 `merge` 做了迁移：内容不变，act 补成 silu。

**situv2 行**：用下面的命令（`--act situv2`）生成。
- SiTUv2 参数取 `ref.SITU`（β 4、β_l 25、clamp 16）。
- β 和 clamp 是 launch 参数，不影响耗时，所以这组行对任意 SiTUv2 参数都适用。
- 与 silu 行的逐点对比见上级 README 6.3 节。

**环境**（MiMo 的行）：8× MI300X（gfx942，304 CU，功耗上限 750 W），ROCm 7.2，torch 2.9.1+rocm7.2.0，FlyDSL 0.3.2，aiter tq/mimo-moe。

**Kimi-K3.1-Pro 的行**：用同一个 tuner 的 `--act situv2` 生成，命令见下一节末尾。

- 环境：1× MI325X（gfx942，304 CU），其余的卡空闲；ROCm 10.0.0，torch 2.11.0+rocm10.0.0，FlyDSL 0.5.5，aiter v0.1.31.post1。
- 单进程、单卡跑完全部 37 个点，`--rounds 5`；约 2 分钟（FlyDSL 缓存已有这些 kernel）。
- 候选只有 6 个（tp2k 的 4 个 base 配置、tp1k 的 bcm1 / bcm2）：896 个本地专家用不了 EP 族，I = 384 用不了 `g2nt4` 和 tp1kq。选中的配置：1–1280 tokens 基本是 `tp2k bm32 g1bcm2 g2base`，1536–3072 是 `tp1k bcm2 ks1`，4096 以上基本是 `tp1k bcm1 ks1`。
- 2、5、7、16、1024 这 5 个点上最快的两个配置相差不到 0.5%，重调时选中的可能换成另一个。

## 生成命令

在包含 `a8w4/` 的目录下运行（pyhip 里是 `src/contrib/flydsl`）。

- 每个 (act, case) 用 4 张卡，每张卡跑 1/4 的 token 点；
- 8 张卡同时跑两个 (act, case)；
- 机器要空闲（先用 `rocm-smi --showuse` 确认没有别的进程在跑）。

```bash
cd pyhip/src/contrib/flydsl
T="1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 320 384 448 512 640 768 1024 1280 1536 2048 2560 3072 4096 6144 8192 12288 16384 24576 32768"
OUT=/tmp/a8w4_tune; mkdir -p $OUT
# tune4 <act> <case> <第一张卡>：在 4 张卡上调一个 (act, case)，第 g 张卡跑第 g 份 token 点
tune4() {
  for g in 0 1 2 3; do
    HIP_VISIBLE_DEVICES=$(($3 + g)) python -m a8w4.tune tune --act $1 --case $2 \
        -t $(echo $T | tr ' ' '\n' | awk -v g=$g 'NR % 4 == g') \
        --out $OUT/$1_$2_$g.csv > $OUT/$1_$2_$g.log 2>&1 &
  done
}

# situv2 行（表里的 situv2 行就是这样生成的）
tune4 situv2 mimo-v2.6-flash-tp8 0; tune4 situv2 mimo-v2.6-flash-ep8 4; wait
# silu 行
tune4 silu mimo-v2.6-flash-tp8 0; tune4 silu mimo-v2.6-flash-ep8 4; wait
tune4 silu mimo-v2.6-flash-tp4 0; wait

grep -h -E "BAD|FAIL" $OUT/*.log           # 被剔除的候选，正常应为空
python -m a8w4.tune merge $OUT/*.csv       # 合并进 a8w4/configs/a8w4_moe_tuned.csv
```

如果 FlyDSL 缓存（`~/.flydsl/cache`）里已经有这些 kernel，每一组 8 个进程约 1 分钟。缓存为空时要先编译，每个配置 5–13 s。

Kimi-K3.1-Pro 的行是在一张卡上生成的：

```bash
HIP_VISIBLE_DEVICES=0 python -m a8w4.tune tune --act situv2 --case kimi-k3.1-pro-tp8 --rounds 5 \
    -t 1 2 3 4 5 6 7 8 $(echo $T | cut -d' ' -f7-) --out $OUT/situv2_kimi-k3.1-pro-tp8.csv \
    > $OUT/situv2_kimi-k3.1-pro-tp8.log 2>&1
python -m a8w4.tune merge $OUT/situv2_kimi-k3.1-pro-tp8.csv
```

- **只更新一部分**（例如只重调 situv2）：只跑对应的 `tune4` 再 `merge`。`merge` 只覆盖同 key 的行（同一 shape、routing、act、token 点和 config），其余行保持不变。
- **整表重新生成**：先合并到一个新文件，确认没问题再替换。否则旧表里已经不再是候选的配置会留在表里：

  ```bash
  python -m a8w4.tune merge $OUT/*.csv --csv /tmp/a8w4_moe_tuned.new.csv
  cp /tmp/a8w4_moe_tuned.new.csv a8w4/configs/a8w4_moe_tuned.csv
  ```

- **测量误差**：8 个进程同时跑时，大 batch 的结果和事后在空闲卡上单独复测相比相差 ±5–8%，方向不固定（见上级 README 6.3 节）。

## 检查

```bash
python -m a8w4.tune show   --act situv2 --case mimo-v2.6-flash-ep8   # 每点最快的配置、各族最快的配置、capture 时的选择
python -m a8w4.tune verify --act situv2 --case mimo-v2.6-flash-ep8 -t 1 20 100 300 1000 3000 20000
python -m pytest a8w4/tests/test_a8w4_moe.py -q -p no:cacheprovider
```

`verify` 走的是 `a8w4_moe` 的查表路径，token 数可以不在调优点上。每个 token 数打印：cos、实测耗时、表中耗时，以及未调优的默认配置的耗时。

## 新 shape、routing 或 act

- **新 shape**：
  - 用 `--shape H,I,E_local,E_global,topk`，EP 再加 `--expert-offset`；
  - 或者在 `tune.py` 的 `CASES` 里加一项；
  - 之后同样 `tune4` 再 `merge`。
- **`--routing hot`**：结果写成另一组行，调用时用 `a8w4_moe(..., routing="hot")` 选这组。
- **`--act`**：可选值见 `ref.ACTS`。
