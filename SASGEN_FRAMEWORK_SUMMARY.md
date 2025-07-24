# SASGEN Framework - 通用材料设计优化框架

## 🎯 项目概述

SASGEN（Structure And properties Adaptive Synthesis via Generative ENgineering）是一个集成的材料设计优化框架，结合了：

- **CIVAE**: 条件逆变分自编码器，用于晶体结构生成
- **BSA**: 鸟群算法，用于潜在空间优化
- **SCO**: 稳定坐标优化器，用于原子坐标优化
- **通用性质优化**: 支持任意材料性质的优化目标
- **多种ML势**: 集成MatterSim、ALIGNN、CHGNet、M3GNet等

## 🏗️ 框架架构

### 核心组件

```
SASGEN/
├── sasgen/
│   ├── __init__.py                    # 包初始化
│   ├── generators.py                  # CIVAE结构生成器
│   ├── optimizers.py                  # BSA优化器 + 通用性质优化
│   ├── sco.py                         # SCO坐标优化器
│   ├── potentials.py                  # 通用ML势接口
│   ├── alignn_formation_energy.py     # ALIGNN形成能预测
│   ├── utils.py                       # 工具函数
│   ├── eval_utils.py                  # 评估工具
│   ├── wyckoff.py                     # Wyckoff位置处理
│   └── civae/                         # CIVAE模型实现
├── main.py                            # 主程序和演示
└── requirements.txt                   # 依赖清单
```

### 关键特性

#### 1. 🎲 **随机结构生成**
- 完全随机生成
- 约束生成（组分、空间群、晶格参数）
- GPU加速

#### 2. ⚙️ **通用性质优化**
- **最小化**: `{"formation_energy": None}`
- **目标值**: `{"band_gap": 2.5}`
- **范围**: `{"band_gap": (1.3, 3.3)}`
- **多性质**: 支持权重分配
- **定制目标**: 光催化等特殊优化

#### 3. 🧠 **智能算法集成**
- **BSA潜在空间优化**: 在CIVAE潜在空间中搜索最优结构
- **SCO坐标优化**: 基于Wyckoff位置的原子坐标优化
- **多目标优化**: 帕累托前沿搜索

#### 4. 🚀 **GPU加速支持**
- CIVAE模型GPU推理
- ML势GPU计算
- 批量结构评估

#### 5. 🔧 **模型自动发现**
- 从`prop_models`目录自动加载性质预测模型
- 支持多种模型格式
- 动态模型选择

## 🚀 使用方法

### 基本用法

```python
from main import SASGEN

# 初始化框架
sasgen = SASGEN(output_dir="./sasgen_output")

# 1. 随机结构生成
random_structures = sasgen.generate_random_structures(
    num_structures=5,
    composition={"Ca": 1, "Ti": 1, "O": 3},  # 可选：指定组分
    space_group=221,                          # 可选：指定空间群
    max_atoms=50
)

# 2. 通用性质优化
optimized_structures = sasgen.optimize_structures(
    property_targets={
        "formation_energy": None,        # 最小化形成能
        "band_gap": (1.5, 3.0)         # 带隙范围1.5-3.0 eV
    },
    property_weights={
        "formation_energy": 1.0,
        "band_gap": 0.5
    },
    num_structures=3,
    bsa_steps=150,
    sco_steps=20
)

# 3. 光催化材料优化
photocatalyst_structures = sasgen.optimize_for_photocatalysis(
    num_structures=3,
    band_gap_range=(1.3, 3.3),
    bsa_steps=150,
    sco_steps=20
)

# 4. 性质分析
analysis_results = sasgen.analyze_properties(
    structures=optimized_structures,
    property_list=['formation_energy', 'band_gap', 'density'],
    output_file="property_analysis.txt"
)
```

### 高级用法

#### 定制目标函数

```python
def custom_photocatalytic_objective(properties):
    """定制光催化目标函数"""
    band_gap = properties.get('band_gap', 10.0)
    formation_energy = properties.get('formation_energy', 10.0)
    
    # 带隙在1.3-3.3 eV范围内得分更高
    if 1.3 <= band_gap <= 3.3:
        band_gap_score = 1.0 - abs(band_gap - 2.3) / 1.0
    else:
        band_gap_score = 0.0
    
    # 形成能越低越好
    formation_energy_score = max(0, 1.0 - formation_energy / 5.0)
    
    return band_gap_score * 0.6 + formation_energy_score * 0.4

# 使用定制目标函数
optimized_structures = sasgen.optimize_structures(
    property_targets={"band_gap": None, "formation_energy": None},
    custom_objective=custom_photocatalytic_objective,
    num_structures=5
)
```

## 📊 性质优化详解

### 支持的性质类型

1. **形成能相关**:
   - `formation_energy`: 形成能 (eV/atom)
   - `ehull`: 能量凸包距离 (eV/atom)

2. **电子性质**:
   - `band_gap`: 带隙 (eV)
   - `dos_ef`: 费米能级态密度

3. **热力学性质**:
   - `Gpbx`: Gibbs自由能 (eV/atom)

4. **结构性质**:
   - `density`: 密度 (g/cm³)
   - `volume`: 体积 (Å³)

### 优化目标类型

| 目标类型 | 语法 | 说明 |
|---------|------|------|
| 最小化 | `{"property": None}` | 寻找最小值 |
| 目标值 | `{"property": 2.5}` | 接近特定值 |
| 范围 | `{"property": (1.0, 3.0)}` | 在指定范围内 |

## 🔧 ML势集成

### 支持的势类型

1. **MatterSim**: 高精度通用势 (GPU优化)
2. **ALIGNN**: 图神经网络势
3. **CHGNet**: 基于图的势
4. **M3GNet**: 材料图网络势
5. **MEGNet**: 材料图网络
6. **ORB**: 轨道势
7. **UMA**: 通用势
8. **DPA-3**: 深度势能原子模型
9. **NEP89**: 神经网络势

### 势的使用

```python
from sasgen.potentials import create_potential

# 自动选择最佳势
potential = create_potential("auto")

# 指定特定势
potential = create_potential("mattersim")
```

## 📈 性能优化

### GPU加速

- 所有ML模型支持GPU加速
- 批量结构评估
- 内存优化的张量操作

### 计算效率

- 并行结构生成
- 缓存机制
- 增量优化

## 🎯 应用示例

### 光催化材料设计

```python
# 设计TiO2基光催化剂
photocatalysts = sasgen.optimize_for_photocatalysis(
    composition={"Ti": 1, "O": 2},
    space_group=136,  # P42/mnm (金红石)
    num_structures=10,
    band_gap_range=(2.0, 3.2)
)
```

### 能源材料优化

```python
# 设计低形成能的钙钛矿材料
perovskites = sasgen.optimize_structures(
    property_targets={
        "formation_energy": None,  # 最小化
        "band_gap": (1.0, 2.0)    # 太阳能电池适用范围
    },
    composition={"Ca": 1, "Ti": 1, "O": 3},
    num_structures=5
)
```

### 超导体候选

```python
# 搜索特定电子性质的材料
superconductors = sasgen.optimize_structures(
    property_targets={
        "dos_ef": (0.5, 2.0),     # 高态密度
        "formation_energy": None   # 稳定性
    },
    num_structures=8
)
```

## 📂 输出文件

### 结构文件
- `POSCAR_*`: VASP格式结构文件
- `trajectory_*.xyz`: 优化轨迹
- `*_analysis.txt`: 性质分析报告

### 分析报告
- 性质统计（均值、标准差、最值）
- 结构排序（按性质值）
- 优化轨迹图

## 🔧 环境配置

### Conda环境

```bash
# 创建环境
conda create -n ssgen python=3.10
conda activate ssgen

# 安装依赖
pip install -r requirements.txt

# GPU支持
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```

### 依赖要求

- Python 3.10+
- PyTorch 2.0+ (CUDA支持)
- PyMatGen 2022+
- ASE 3.22+
- DGL 1.0+
- 各ML势的特定依赖

## 🎉 完整演示

运行完整演示：

```bash
python main.py
```

演示内容：
1. 随机结构生成（有约束和无约束）
2. 形成能最小化
3. 带隙目标优化
4. 带隙范围优化
5. 多性质优化
6. 光催化优化
7. 性质分析

## 📊 性能基准

### 生成速度
- 随机生成: ~1-2秒/结构
- BSA优化: ~20-50秒/结构（50步）
- SCO优化: ~10-30秒/结构（20步）

### 内存使用
- 基本模式: ~2-4 GB GPU内存
- 批量模式: ~6-8 GB GPU内存

## 🔮 未来扩展

1. **更多ML势集成**
2. **分布式计算支持**
3. **Web界面**
4. **数据库集成**
5. **实验验证模块**

## 📚 参考文献

1. CIVAE: Conditional Inverse Variational Autoencoder
2. BSA: Bird Swarm Algorithm
3. ALIGNN: Atomistic Line Graph Neural Network
4. MatterSim: Universal Machine Learning Potential

---

**SASGEN**: 让材料设计变得智能、高效、通用！ 🚀 