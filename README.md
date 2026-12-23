# StageCrystal

`Python ≥ 3.10` · `PyTorch ≥ 2.4` · `CPU / CUDA` · `YAML presets`

**Staged crystal generation for crystal structure prediction (CSP) and property-conditioned inverse design.** StageCrystal 将晶体生成解耦为化学组成（composition）、晶格参数（lattice）和分数坐标（fractional coordinates）三个条件衔接的独立模块：
- **MP-20 CSP**：给定化学组成，双模块合计 **65,423,886（65.42 M）** 参数。
- **3.0 eV 带隙逆向设计**：按目标性质依次生成组成、晶格与坐标，三模块合计 **41,896,443（41.89 M）** 参数（含去 FiLM 与条件前缀消融预设）。

## Quick start

在仓库根目录执行。建议按硬件环境先安装合适的 PyTorch 版本。

```bash
python -m pip install -e ".[test]"
stagecrystal inspect-config --config configs/mp20_65m_eval.yaml
python -m pytest -v tests
```

准备 DiffCSP 格式的 `data/raw_diffcsp/{train,val,test}.csv`，每条记录含 `material_id` 和 `cif`。如已有兼容的缓存和权重，可直接从生成步骤开始。

```bash
# MP-20 CSP（给定组成预测结构）
stagecrystal prep --config configs/base.yaml --set runtime.num_workers=4
stagecrystal train-lattice --config configs/mp20_65m_lattice.yaml
stagecrystal train-coord --config configs/mp20_65m_coord.yaml
stagecrystal generate --config configs/mp20_65m_eval.yaml
stagecrystal eval --config configs/mp20_65m_eval.yaml --set runtime.num_workers=4

# Alex-MP-20 3.0 eV 目标带隙逆向设计（组成 -> 晶格 -> 坐标）
stagecrystal prep --config configs/bandgap/base.yaml --set runtime.num_workers=4
stagecrystal train-composition --config configs/bandgap/composition.yaml
stagecrystal train-lattice --config configs/bandgap/lattice.yaml
stagecrystal train-coord --config configs/bandgap/coord.yaml
stagecrystal generate-inverse --config configs/bandgap/generate_3ev.yaml
```

默认读取 `checkpoints/lat_new_opt/best_val_l1.pt` 和 `checkpoints/M2_B3_anchor50/ep170.pt`。坐标模型沿用原实验在验证集上选出的第 170 轮，重新训练时可通过 `generation.coord_checkpoint` 指向自己的权重。自定义权重的示例如下。

```bash
stagecrystal generate --config configs/mp20_65m_eval.yaml --set generation.lattice_checkpoint=weights/lat.pt --set generation.coord_checkpoint=weights/coord.pt --set generation.protocol=greedy
stagecrystal eval --config configs/mp20_65m_eval.yaml --set generation.protocol=greedy
```

## Architecture

| 阶段 | 预设 | 参数量 | 配置（相对 `configs/`） |
|---|---|---:|---|
| CSP 晶格 | Lat_S | 7,451,718 | `scaling/mp20_lat_S.yaml` |
| CSP 晶格 | 无 FiLM | 17,973,126 | `ablation/mp20_no_film_lattice.yaml` |
| CSP 晶格 | Lat_Base | 26,682,246 | `mp20_65m_lattice.yaml` |
| CSP 晶格 | Lat_L | 51,801,606 | `scaling/mp20_lat_L.yaml` |
| CSP 坐标 | Coord_XS | 6,639,484 | `scaling/mp20_coord_XS.yaml` |
| CSP 坐标 | Coord_S | 18,328,066 | `scaling/mp20_coord_S.yaml` |
| CSP 坐标 | Coord_Base | 38,741,640 | `mp20_65m_coord.yaml` |
| CSP 坐标 | Coord_L | 127,772,052 | `scaling/mp20_coord_L.yaml` |
| CSP 坐标 | Coord_XL | 175,039,398 | `scaling/mp20_coord_XL.yaml` |
| 带隙组成 | Composition (1D cond) | 6,469,753 | `bandgap/composition.yaml` |
| 带隙晶格 | Lattice (1D cond, FiLM) | 26,683,398 | `bandgap/lattice.yaml` |
| 带隙晶格 | Lattice (w/o FiLM) | 17,974,278 | `bandgap/lattice_no_film.yaml` |
| 带隙坐标 | Coord (cross-attention) | 8,743,292 | `bandgap/coord.yaml` |
| 带隙坐标 | Coord (prefix ablation) | 6,695,548 | `bandgap/coord_prefix.yaml` |

1. **CompositionDecoder** 在给定目标带隙条件前缀下，以因果 Transformer 自回归采样元素序列，直至终止符 `EOS` 或达到长度上限（CSP 任务跳过该阶段）。
2. **Transformer（晶格）** 将原子序数序列作为 FiLM 条件，用全局标记回归晶胞（unit cell）的三个边长和三个夹角；带隙任务同时引入性质条件 token。训练目标为按配置向量归一化的 L1 损失。
3. **SATGPT（坐标）** 依次预测每个原子的 x、y、z 分数坐标（默认 100 周期分箱），默认经交叉注意力读取组成、晶格与可选性质条件；同时支持条件前缀消融（`condition_mode: prefix`）。MP-20 训练采用周期邻 bin 平滑（0.96 / 0.02 / 0.02）与 50% 概率周期平移；带隙任务采用标准交叉熵与 100% 随机周期平移。
4. **优化与推理** 支持分组或全参数 AdamW、线性预热与余弦退火、SDPA 训练与整数反馈 KV-cache 推理。`generate-inverse` 端到端串联三阶段并同时导出 `candidates.npz` 与供 MatterSim / DFT 下游筛选使用的 ASE `generated.traj`（附 `generate_3ev_no_film.yaml` 与 `generate_3ev_prefix.yaml` 消融预设）。

## Configuration

`configs/base.yaml` 提供数据、运行环境、优化和匹配参数。子文件通过 `extends` 递归继承，父文件路径相对当前 YAML 文件解析。多个父文件按声明顺序合并，后者覆盖前者。映射递归合并，列表整体替换。`only` 可限定导入的配置段，便于组合不同规模的两阶段模型。

```yaml
# Save as configs/large_eval.yaml
extends:
  - mp20_65m_eval.yaml
  - {path: scaling/mp20_lat_L.yaml, only: [lattice]}
  - {path: scaling/mp20_coord_L.yaml, only: [coord]}
generation:
  lattice_checkpoint: checkpoints/Lat_L/best_val_l1.pt
  coord_checkpoint: checkpoints/Coord_L/best_val_ce.pt
  output_dir: outputs/large
```

其余相对路径均从工作目录解析。`--set` 可重复使用，支持布尔值、数值、列表和嵌套字段，未知键会报错。

```bash
stagecrystal inspect-config --config configs/mp20_65m_coord.yaml --set training.lr=2e-4 --set training.batch_size=32
stagecrystal train-lattice --config configs/ablation/mp20_no_film_lattice.yaml
stagecrystal train-coord --config configs/scaling/mp20_coord_L.yaml
```

- `runtime.device=auto` 优先使用 CUDA。精度为 `auto` 时，CUDA 优先 BF16，其次 FP16，CPU 使用 FP32。基准晶格训练与官方生成预设指定 FP32。显存不足时可降低批量大小。改变生成批量大小也会改变随机数分配。
- `runtime.num_workers=auto` 取逻辑 CPU 数。预处理与评估默认采用 `spawn`，内存受限时可设为 1。Linux 可选择 `fork`。Windows 始终使用 `spawn`。
- `data.max_atoms` 是数据填充宽度，须满足 `lattice.max_atoms >= data.max_atoms` 和 `coord.max_length >= 1 + 3 * data.max_atoms`。坐标条件序列保留前导标记，每个元素重复三次。
- 训练目录包含 `resolved_config.yaml`、`metrics.jsonl`、最佳权重、指定轮次的权重和 `last.pt`。再次训练请更换 `training.output_dir`，或明确设置 `training.overwrite=true`。权重文件用于推理，不包含优化器断点。

## Data and evaluation

预处理保留原子数和体积，检查换基矩阵为整数矩阵且行列式绝对值为 1。Niggli 约化（Niggli reduction）失败或角度越界时，使用 spglib 和更小的容差重新约化。训练集和验证集按元素、Wyckoff 位置和图遍历顺序排列，平移第一原子至原点。

| 文件 | 内容 |
|---|---|
| `data/train.npz`、`data/val.npz` | 单原点样本，字段为 `group, Z, prop, ptr, coords` |
| `data/diag.npy` | 按原子数分层抽取的验证集索引，默认 2,000 条 |
| `data/test_input.npz` | 仅含 `Z, ptr`，生成时不读取测试参考结构 |
| `data/test_ref.traj` | 按原始 CSV 顺序保存的测试参考结构 |

`generation.protocol` 默认选择 `multi`。生成和评估时使用相同的 split、protocol、mode 及 K。结果写入 `generation.output_dir/<split>/<protocol>/<mode>/`。候选文件 `candidates.npz` 中 `prop` 和 `coords` 的前两维为尝试次数与目标数，`ids` 保存目标索引。评分写入 `metrics.json`。

| Protocol | K | T | top-k | σ |
|---|---:|---:|---:|---:|
| greedy | 1 | 0.1 | 1 | 0 |
| fixed | 1 | 0.8 | 5 | 0.05 |
| multi | 20 | 1.5 | 10 | 0.55 |
| multiscale | 20 | 0.8 / 1.5 | 5 / 10 | 1×0.05, 4×0.35, 8×0.55, 5×0.80, 2×1.00 |
| size_multiscale | 20 | 0.8 / 1.5 | 5 / 10 | `n≤10`: 1×0.05, 3×0.35, 6×0.55, 6×0.80, 4×1.00; `n>10`: 2×0.05, 6×0.35, 8×0.55, 4×0.80 |

启用尺寸自适应多尺度晶格扰动采样（同 65.42 M 权重、同 20 候选预算、零重训，在 MP-20 全部 9,046 测试晶体上实现 81.33% MR@20 / 0.0804 RMSE）：

```bash
stagecrystal generate --config configs/mp20_65m_eval.yaml --set generation.protocol=size_multiscale
stagecrystal eval --config configs/mp20_65m_eval.yaml --set generation.protocol=size_multiscale
```

`free` 允许第一原子自由采样，`pinned` 固定其三个坐标为零。无 FiLM 预设独立采用 σ = 1.30。需要重新选择参数时，先执行验证集搜索，再使用锁定设置生成与评估。

```bash
stagecrystal sweep --config configs/mp20_65m_eval.yaml --set "sweep.modes=[free,pinned]"
stagecrystal generate --config configs/mp20_65m_eval.yaml --set generation.use_lock=true
stagecrystal eval --config configs/mp20_65m_eval.yaml --set generation.use_lock=true
```

搜索只使用验证集。先按严格匹配数排序，开启旧协议时再比较旧协议匹配数，随后优先较小的 σ 和 T。`selection.json` 和 `selection.sha256` 保存并校验选择结果、权重与验证数据指纹。使用锁时需保留对应验证文件。

严格几何匹配（geom_strict）要求晶胞体积大于 0.1 Å³、最短周期距离至少 0.5 Å，包括原子自身的非零周期镜像。使用 Minkowski 约化和倒格矢界枚举平移，随后调用 pymatgen StructureMatcher，参数为 `ltol=0.3, stol=0.5, angle_tol=10, allow_subset=false`。默认关闭旧协议，可用 `evaluation.include_legacy=true` 同时报出。无需 SMACT。

**MR** 是至少一次匹配成功的目标比例。**RMSE** 对每个匹配目标取最小归一化均方根位移，再对匹配目标求平均。没有匹配时为 `null`。无效候选保留在分母中，不补采样。

## Reproducibility

测试兼容 pytest 和标准库 unittest。将环境变量 `STAGECRYSTAL_CHECKPOINTS` 指向原始 `bundle/checkpoints`，可验证官方权重的 SHA256 与严格加载。若仅保留了 `bundle` 同级的 `mp20_clean_base_ckpts.tar.gz`，测试直接从内存读取两份权重。未提供原始权重时，这一项会跳过。

```bash
python -m pytest -v tests
python -m unittest discover -s tests -v
```

模型权重加载支持原始参数字典及 `state_dict`、`weights`、`raw`、`model_state`、`prop_model_state`。加载器只移除统一包裹前缀，始终执行严格键名与形状检查。

## Changelog

**0.2.0** 完整整合 3.0 eV 目标带隙逆向设计三阶段框架：`CompositionDecoder` 组成生成器、性质条件晶格与坐标模块、条件前缀坐标消融、`train-composition` 与 `generate-inverse` CLI 命令、全套 `configs/bandgap/` YAML 预设及 CPU 端到端单元测试。

**0.1.1** 新增紧凑规模缩放预设 `Lat_S`（7.45 M）、`Coord_S`（18.33 M）与 `Coord_XS`（6.64 M），完整覆盖 14.09 M–179.57 M 模块缩放配置及对应参数量单元测试。

**0.1.0** 整合 MP-20 双阶段训练、FiLM 消融和扩展预设。统一 YAML 和 CLI，加入跨平台多进程评估、整数反馈解码、验证集参数锁及 CPU 端到端测试。
