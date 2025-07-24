# SASGEN Universal Property Optimization Framework

## 概述

SASGEN通用性质优化框架提供了一个灵活、可扩展的材料性质优化系统，支持：

- **任意材料性质优化**：用户可以输入性质字符串，系统自动从`property_models`文件夹搜索同名模型
- **灵活的目标设定**：支持最小化、目标值、范围优化
- **定制目标函数**：支持用户定义的复杂目标函数（如光催化）
- **自动模型发现**：从`prop_models/`目录自动加载性质模型
- **多性质权重组合**：支持多个性质的加权优化

## 主要特性

### 1. 通用性质目标设定

```python
# 性质目标的三种设定方式：
property_targets = {
    "formation_energy": None,        # 最小化（None表示取最小值）
    "band_gap": 2.5,                # 目标特定值
    "density": (2.0, 5.0)           # 范围优化（最小值，最大值）
}
```

### 2. 自动模型发现

系统会自动搜索`prop_models/`目录下的同名文件夹：

```
prop_models/
├── formation_energy/
│   ├── epoch=xxx-step=xxx.ckpt
│   └── hparams.yaml
├── band_gap/
│   ├── epoch=xxx-step=xxx.ckpt
│   └── hparams.yaml
├── ehull/
│   └── ...
└── custom_property/
    └── ...
```

### 3. 定制目标函数

支持用户定义的复杂目标函数：

```python
def custom_objective(structure, property_models):
    """用户定制的目标函数"""
    # 获取性质预测
    fe_model = property_models.get('formation_energy')
    bg_model = property_models.get('band_gap')
    
    fe = fe_model.predict_structure(structure)
    bg = bg_model.predict_structure(structure)
    
    # 定制评分逻辑
    score = fe + 0.5 * abs(bg - 2.0)  # 低形成能 + 接近2.0eV带隙
    return score
```

## 使用方法

### 基本优化

```python
from main import SASGEN

# 初始化SASGEN
sasgen = SASGEN(output_dir="./optimization_results")

# 设置性质目标
property_targets = {
    "formation_energy": None  # 最小化形成能
}

# 运行优化
structures = sasgen.optimize_structures(
    property_targets=property_targets,
    num_structures=3,
    bsa_steps=100,
    sco_steps=20
)
```

### 多性质优化

```python
# 多性质目标
property_targets = {
    "formation_energy": None,      # 最小化
    "band_gap": (1.3, 3.3),      # 范围
    "density": 4.0                # 目标值
}

# 性质权重
property_weights = {
    "formation_energy": 1.0,
    "band_gap": 0.5,
    "density": 0.3
}

# 运行多性质优化
structures = sasgen.optimize_structures(
    property_targets=property_targets,
    property_weights=property_weights,
    num_structures=3,
    bsa_steps=150
)
```

### 带约束优化

```python
# 在指定组分和空间群约束下优化
structures = sasgen.optimize_structures(
    property_targets={"formation_energy": None},
    composition={"Li": 1, "Fe": 1, "O": 4},  # 锂铁氧化物
    space_group=63,                           # Cmcm空间群
    num_structures=2
)
```

### 光催化材料优化

```python
# 使用内置光催化优化
structures = sasgen.optimize_for_photocatalysis(
    num_structures=3,
    band_gap_range=(1.3, 3.3),  # 光催化合适的带隙范围
    bsa_steps=150
)

# 或使用通用框架 + 定制目标函数
from sasgen.optimizers import create_photocatalytic_objective

structures = sasgen.optimize_structures(
    property_targets={
        "band_gap": (1.3, 3.3),
        "ehull": None,
        "Gpbx": None
    },
    custom_objective=create_photocatalytic_objective(),
    num_structures=3
)
```

### 定制目标函数优化

```python
def my_custom_objective(structure, property_models):
    """定制目标函数示例"""
    try:
        # 获取需要的性质模型
        fe_model = property_models.get('formation_energy')
        bg_model = property_models.get('band_gap')
        
        # 预测性质
        fe = fe_model.predict_structure(structure)[0]
        bg = bg_model.predict_structure(structure)[0]
        
        # 定制评分逻辑
        if 1.5 <= bg <= 3.0:  # 合适的带隙范围
            return fe  # 最小化形成能
        else:
            return 100.0  # 带隙不合适，大惩罚
            
    except Exception:
        return 100.0

# 使用定制目标函数
structures = sasgen.optimize_structures(
    property_targets={"formation_energy": None, "band_gap": None},
    custom_objective=my_custom_objective,
    num_structures=2
)
```

## 演示脚本

运行综合演示：

```bash
# 运行所有优化模式的演示
python universal_property_optimization_demo.py --mode all --num_structures 2 --max_steps 50

# 运行特定模式
python universal_property_optimization_demo.py --mode formation_energy --num_structures 3 --max_steps 100

# 可用模式：
# - formation_energy: 形成能最小化
# - band_gap_target: 带隙目标值优化
# - band_gap_range: 带隙范围优化
# - multi_property: 多性质优化
# - photocatalyst: 光催化材料优化
# - custom_objective: 定制目标函数优化
# - constrained: 约束优化
# - auto_discovery: 模型自动发现演示
```

## API参考

### SASGEN.optimize_structures()

主要的通用优化方法：

```python
def optimize_structures(self,
                      property_targets: Dict[str, Union[float, Tuple[float, float], None]],
                      num_structures: int = 3,
                      composition: Optional[Dict[str, int]] = None,
                      space_group: Optional[int] = None,
                      lattice_params: Optional[Dict] = None,
                      bsa_steps: int = 150,
                      sco_steps: int = 20,
                      max_atoms: int = 50,
                      property_weights: Optional[Dict[str, float]] = None,
                      property_models_dir: str = "prop_models",
                      custom_objective: Optional[Callable] = None) -> List[Structure]
```

**参数说明：**

- `property_targets`: 性质目标字典
  - `None`: 最小化该性质
  - `float`: 目标特定值
  - `(min, max)`: 范围优化
- `property_weights`: 性质权重字典
- `property_models_dir`: 性质模型目录路径
- `custom_objective`: 定制目标函数
- 其他参数：结构数量、约束条件、优化步数等

### UniversalPropertyOptimizer类

核心优化器类：

```python
class UniversalPropertyOptimizer:
    def __init__(self, 
                 property_targets: Dict[str, Union[float, Tuple[float, float]]],
                 property_weights: Optional[Dict[str, float]] = None,
                 property_models_dir: str = "prop_models",
                 custom_objective: Optional[Callable] = None)
    
    def evaluate_structure(self, structure: Structure) -> float
    def get_property_predictions(self, structures: List[Structure]) -> Dict[str, List[float]]
    def save_structures_with_properties(self, structures: List[Structure], ...)
```

## 扩展指南

### 添加新的性质模型

1. 在`prop_models/`创建新的性质文件夹
2. 放入模型检查点文件（`.ckpt`）和超参数文件（`hparams.yaml`）
3. 系统会自动发现并加载模型

### 创建定制目标函数

```python
def create_my_objective() -> Callable:
    """创建定制目标函数工厂"""
    def my_objective(structure: Structure, property_models: Dict[str, Callable]) -> float:
        # 实现定制逻辑
        return score
    return my_objective

# 使用
custom_obj = create_my_objective()
sasgen.optimize_structures(..., custom_objective=custom_obj)
```

## 输出结果

优化完成后，会在指定输出目录生成：

- `POSCAR_optimized_*`: 优化后的结构文件
- `optimized_analysis.txt`: 性质分析报告
- `optimization_poscars/`: 优化过程中的结构（带性质值文件名）
- `bsa_trajectories/`: BSA优化轨迹（如果启用）

## 注意事项

1. **模型兼容性**：确保性质模型与当前PyTorch版本兼容
2. **内存使用**：大规模优化可能需要较多内存
3. **计算时间**：BSA步数和结构数量会显著影响计算时间
4. **约束处理**：约束在结构生成阶段应用，而非后过滤

## 故障排除

### 常见问题

1. **模型加载失败**
   - 检查`property_models_dir`路径是否正确
   - 确认模型文件完整性
   - 查看日志中的详细错误信息

2. **性质预测失败**
   - 验证结构是否有效
   - 检查模型是否支持该元素组合
   - 考虑使用fallback模型

3. **优化收敛慢**
   - 增加BSA步数
   - 调整种群大小
   - 检查目标函数设计

### 调试模式

启用详细日志以获取更多信息：

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 更新历史

- **v2.0**: 引入通用性质优化框架
- **v2.1**: 添加自动模型发现功能
- **v2.2**: 增强定制目标函数支持

---

此框架基于原有的`old_file/bird_swarm_opt_symgen.py`、`objective_function.py`和`evaluate_guangcui_symgen.py`实现，提供了更加通用和灵活的材料性质优化解决方案。 