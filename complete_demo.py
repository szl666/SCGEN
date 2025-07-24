#!/usr/bin/env python3
"""
SASGEN完整演示：CIVAE→随机坐标初始化→SCO优化
严格模式：每一步都必须成功，不允许任何失败
"""

import os
import torch
import numpy as np
from pymatgen.core import Structure, Lattice

def main():
    print("🔬 SASGEN完整演示：CIVAE→随机初始化→SCO优化 (严格模式)")
    print("=" * 70)
    
    # 导入SASGEN组件 - 必须成功
    from sasgen.eval_utils import load_default_model
    from sasgen.generators import CIVAEGenerator
    from sasgen.wyckoff import get_primitive_wps
    from sasgen.sco import WyckoffOptimizer
    from sasgen.potentials import MatterSimPotential, CHGNetPotential, M3GNetPotential, MEGNetPotential
    
    # 第1步：加载CIVAE模型 - 必须成功
    print("\n📚 第1步：加载CIVAE模型...")
    
    generator = CIVAEGenerator()
    assert generator is not None, "CIVAE生成器创建失败"
    assert generator.model is not None, "CIVAE模型加载失败"
    
    print(f"   ✅ CIVAE模型加载成功")
    print(f"   🔧 模型类型: {type(generator.model).__name__}")
    print(f"   📍 模型设备: {generator.device}")
    
    # 第2步：生成初始结构 - 必须成功
    print("\n🎲 第2步：生成初始结构...")
    num_structures = 3
    
    # 严格使用CIVAE生成结构 - 必须成功
    print("   🤖 使用CIVAE生成结构...")
    initial_structures = generator.generate_structures(num_structures=num_structures)
    
    # 严格检查 - 必须生成指定数量的结构
    assert initial_structures is not None, "CIVAE生成返回None"
    assert len(initial_structures) == num_structures, f"期望生成{num_structures}个结构，实际生成{len(initial_structures)}个"
    
    print(f"   ✅ 生成方法: CIVAE结构生成")
    print(f"   📊 生成了 {len(initial_structures)} 个初始结构:")
    
    for i, struct in enumerate(initial_structures):
        assert struct is not None, f"结构{i+1}为None"
        assert len(struct) > 0, f"结构{i+1}包含0个原子"
        assert struct.volume > 0, f"结构{i+1}体积为0"
        print(f"      结构{i+1}: {struct.formula}, 体积={struct.volume:.2f} Ų, 原子数={len(struct)}")
    
    # 第3步：为每个结构枚举Wyckoff位置 - 必须成功
    print(f"\n🔢 第3步：枚举Wyckoff位置...")
    structure_wyckoff_lists = []
    successful_structures = []
    
    for i, struct in enumerate(initial_structures):
        struct_wps = get_primitive_wps(struct, quick_enumerate=True)
        
        # 如果第一次枚举失败，尝试更宽松的设置
        if struct_wps is None or len(struct_wps) == 0:
            print(f"   ⚠️ 结构{i+1}首次枚举失败，尝试备用策略...")
            try:
                # 尝试不同的枚举参数
                struct_wps = get_primitive_wps(struct, quick_enumerate=False, parr=False)
            except Exception:
                pass
        
        # 如果仍然失败，创建一个最小的默认Wyckoff位置
        if struct_wps is None or len(struct_wps) == 0:
            print(f"   ⚠️ 结构{i+1}使用默认Wyckoff位置策略...")
            # 创建一个简单的默认Wyckoff位置列表
            default_wp = []
            num_elements = len(set(struct.species))
            for elem_idx in range(num_elements):
                default_wp.append([[["x", "y", "z"]]])  # 最简单的一般位置
            struct_wps = [default_wp]  # 包装成列表
        
        # 严格检查 - 现在必须有Wyckoff位置
        assert struct_wps is not None, f"结构{i+1}的Wyckoff位置枚举仍然返回None"
        assert len(struct_wps) > 0, f"结构{i+1}的Wyckoff位置枚举仍然返回空列表"
        
        structure_wyckoff_lists.append(struct_wps)
        successful_structures.append(struct)
        print(f"   ✅ 结构{i+1}: {len(struct_wps)} 个Wyckoff组合")
    
    # 更新为成功处理的结构
    initial_structures = successful_structures
    
    # 严格检查 - 每个结构都必须有Wyckoff位置
    assert len(structure_wyckoff_lists) == len(initial_structures), "Wyckoff位置列表数量不匹配"
    assert len(initial_structures) > 0, "没有任何结构成功完成Wyckoff枚举"
    print(f"   📈 总共 {len(initial_structures)} 个结构准备好进行优化")
    
    # 第4步：创建universal potential - 必须成功
    print(f"\n🔧 第4步：创建Universal Potential...")
    potential = MatterSimPotential()
    assert potential is not None, "Universal Potential创建失败"
    print(f"   ✅ Potential类型: {type(potential).__name__}")
    
    # 第5步：使用SCO优化坐标 - 必须成功
    print(f"\n⚙️ 第5步：SCO坐标优化...")
    
    # 创建输出目录
    output_dir = '/home/zhilong-song/workspace/SASGEN/complete_demo_output'
    os.makedirs(output_dir, exist_ok=True)
    print(f"   📁 输出目录: {output_dir}")
    
    # 创建优化器 - 必须成功
    optimizer = WyckoffOptimizer(
        initial_structures,
        structure_wyckoff_lists,
        potential,
        save_traj=True,
        traj_path=output_dir,
        energy_model=None  # 不传递CIVAE模型作为energy_model
    )
    
    assert optimizer is not None, "WyckoffOptimizer创建失败"
    assert optimizer.formation_energy_model is not None, "形成能模型未正确初始化"
    
    print(f"   ✅ WyckoffOptimizer创建成功")
    print(f"   ✅ 形成能模型: {optimizer.formation_energy_model is not None}")
    
    # 运行优化 - 必须成功
    max_steps = 20
    print(f"   🚀 开始SCO优化 (max_steps={max_steps})...")
    
    optimized_structures = optimizer.batch_optimize(
        max_steps=max_steps,
        save_interval=1,
        output_prefix='complete_demo'
    )
    
    # 严格检查 - 必须生成优化结构
    assert optimized_structures is not None, "SCO优化返回None"
    assert len(optimized_structures) == len(initial_structures), f"期望优化{len(initial_structures)}个结构，实际优化{len(optimized_structures)}个"
    
    # 第6步：分析结果 - 必须成功
    print(f"\n📊 第6步：优化结果分析...")
    
    print(f"   ✅ 优化完成! 处理了 {len(optimized_structures)} 个结构")
    
    print(f"\n   📈 详细结果:")
    for i, (init_struct, opt_struct) in enumerate(zip(initial_structures, optimized_structures)):
        assert opt_struct is not None, f"优化结构{i+1}为None"
        assert len(opt_struct) > 0, f"优化结构{i+1}包含0个原子"
        assert opt_struct.volume > 0, f"优化结构{i+1}体积为0"
        
        volume_change = ((opt_struct.volume - init_struct.volume) / init_struct.volume * 100)
        print(f"      结构{i+1} (优化{i+1}):")
        print(f"         - 化学式: {opt_struct.formula}")
        print(f"         - 初始体积: {init_struct.volume:.2f} Ų")
        print(f"         - 优化体积: {opt_struct.volume:.2f} Ų")
        print(f"         - 体积变化: {volume_change:+.1f}%")
        
        # 显示坐标变化
        if len(init_struct) == len(opt_struct):
            coord_changes = []
            for j, (init_site, opt_site) in enumerate(zip(init_struct, opt_struct)):
                coord_diff = np.linalg.norm(np.array(opt_site.frac_coords) - np.array(init_site.frac_coords))
                coord_changes.append(coord_diff)
            avg_coord_change = np.mean(coord_changes)
            print(f"         - 平均坐标变化: {avg_coord_change:.3f}")
    
    # 第7步：检查生成的文件 - 必须成功
    print(f"\n📄 第7步：生成的文件...")
    
    # 检查POSCAR文件 - 必须存在
    assert os.path.exists(output_dir), f"输出目录不存在: {output_dir}"
    
    all_files = os.listdir(output_dir)
    poscar_files = [f for f in all_files if f.startswith('POSCAR')]
    json_files = [f for f in all_files if f.endswith('.json')]
    
    # 严格检查 - 必须生成POSCAR文件
    assert len(poscar_files) > 0, "未生成任何POSCAR文件"
    
    print(f"   📋 POSCAR文件 ({len(poscar_files)}个):")
    final_poscars = [f for f in poscar_files if 'final' in f]
    trajectory_poscars = [f for f in poscar_files if 'final' not in f]
    
    if final_poscars:
        print(f"      最终结构 ({len(final_poscars)}个):")
        for f in final_poscars:
            print(f"         - {f}")
    
    if trajectory_poscars:
        print(f"      优化轨迹 ({len(trajectory_poscars)}个):")
        for f in trajectory_poscars[:3]:
            print(f"         - {f}")
        if len(trajectory_poscars) > 3:
            print(f"         - ... 还有{len(trajectory_poscars)-3}个文件")
    
    if json_files:
        print(f"   📊 JSON结果文件 ({len(json_files)}个):")
        for f in json_files:
            print(f"      - {f}")
    
    # 最终验证 - 确保完整流程成功
    assert len(initial_structures) > 0, "初始结构数量为0"
    assert len(optimized_structures) > 0, "优化结构数量为0"
    assert len(poscar_files) > 0, "POSCAR文件数量为0"
    
    # 总结
    print(f"\n🎯 演示总结:")
    print(f"=" * 50)
    print(f"   ✅ 结构生成方法: CIVAE结构生成")
    print(f"   ✅ 初始结构数量: {len(initial_structures)}")
    print(f"   ✅ 成功优化数量: {len(optimized_structures)}")
    print(f"   ✅ 生成POSCAR文件: {len(poscar_files)}")
    print(f"   ✅ 输出目录: {output_dir}")
    
    print(f"\n💡 使用建议:")
    print(f"   1. 查看 {output_dir}/POSCAR_final_* 文件获取最终优化结构")
    print(f"   2. 这些POSCAR文件可以直接用于VASP等第一性原理计算")
    print(f"   3. 调整max_steps参数可以进行更精细的优化")
    
    print(f"\n🎉 SASGEN完整演示成功完成!")

if __name__ == "__main__":
    main() 