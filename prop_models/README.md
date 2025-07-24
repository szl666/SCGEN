# Property Models Directory

这个目录用于存放SASGEN通用性质优化框架的材料性质预测模型。

## 目录结构

```
prop_models/
├── formation_energy/
│   ├── epoch=xxx-step=xxx.ckpt    # 模型检查点文件
│   └── hparams.yaml               # 超参数文件
├── band_gap/
│   ├── epoch=xxx-step=xxx.ckpt
│   └── hparams.yaml
├── ehull/
│   ├── epoch=xxx-step=xxx.ckpt
│   └── hparams.yaml
└── your_custom_property/
    ├── epoch=xxx-step=xxx.ckpt
    └── hparams.yaml
```

## 如何添加新的性质模型

1. **创建性质文件夹**：
   ```bash
   mkdir prop_models/your_property_name
   ```

2. **放入模型文件**：
   - `epoch=xxx-step=xxx.ckpt`: PyTorch Lightning模型检查点
   - `hparams.yaml`: 模型超参数配置文件

3. **使用示例**：
   ```python
   from main import SASGEN
   
   sasgen = SASGEN()
   
   # 系统会自动发现并加载 your_property_name 模型
   structures = sasgen.optimize_structures(
       property_targets={"your_property_name": target_value}
   )
   ```

## 支持的模型类型

- **ALIGNN模型**：基于图神经网络的材料性质预测
- **其他PyTorch模型**：只要提供正确的检查点和配置文件

## 自动发现机制

SASGEN会自动：
1. 扫描 `prop_models/` 目录下的所有子文件夹
2. 查找 `.ckpt` 和 `hparams.yaml` 文件
3. 根据文件夹名称创建对应的性质预测器
4. 如果本地模型不可用，会自动使用ALIGNN作为fallback

## 注意事项

- 文件夹名称必须与要预测的性质名称一致
- 确保模型文件完整且兼容当前PyTorch版本
- 大型模型文件可能需要较长的加载时间 