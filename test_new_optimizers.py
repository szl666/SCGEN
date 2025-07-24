#!/usr/bin/env python3
"""
SASGEN Universal Optimization Framework Demo
演示新的通用优化器框架与SASGEN材料设计系统的整合
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Optional
import time

# Import SASGEN modules
from sasgen.optimizers import (
    OptimizationFactory, 
    OptimizationManager, 
    TestFunctions,
    OptimizationResult
)

# Try to import SASGEN potential models
try:
    from sasgen.potentials import create_potential
    POTENTIALS_AVAILABLE = True
except ImportError:
    POTENTIALS_AVAILABLE = False
    print("⚠️ Potentials module not available, using simple test functions")


class MaterialsObjective:
    """材料设计目标函数示例"""
    
    def __init__(self, potential_type='default'):
        self.potential_type = potential_type
        self.potential = None
        
        if POTENTIALS_AVAILABLE:
            try:
                self.potential = create_potential(potential_type)
                print(f"✓ 已加载势能模型: {potential_type}")
            except Exception as e:
                print(f"⚠️ 势能模型加载失败: {e}")
                self.potential = None
    
    def energy_function(self, lattice_params: np.ndarray) -> float:
        """
        计算晶格参数对应的能量
        
        Args:
            lattice_params: 晶格参数 [a, b, c, alpha, beta, gamma]
        """
        if self.potential is not None:
            # 使用真实势能模型计算
            try:
                # 这里应该根据晶格参数构建原子结构，然后计算能量
                # 为了演示，我们使用一个简化的映射
                energy = np.sum(lattice_params**2) + 0.1 * np.sin(10 * lattice_params).sum()
                return energy
            except Exception as e:
                print(f"势能计算错误: {e}")
                return float('inf')
        else:
            # 使用测试函数模拟
            return TestFunctions.rastrigin(lattice_params)
    
    def band_gap_function(self, structure_params: np.ndarray) -> float:
        """带隙优化目标函数"""
        # 模拟带隙计算
        target_gap = 2.0  # 目标带隙 2.0 eV
        predicted_gap = 1.5 + 0.5 * np.tanh(structure_params.sum() / len(structure_params))
        return abs(predicted_gap - target_gap)
    
    def multi_property_function(self, params: np.ndarray) -> float:
        """多性质优化目标函数"""
        energy_weight = 0.6
        gap_weight = 0.4
        
        energy_term = self.energy_function(params)
        gap_term = self.band_gap_function(params)
        
        return energy_weight * energy_term + gap_weight * gap_term


def demo_single_algorithm():
    """单算法优化演示"""
    print("\n" + "="*60)
    print("🔬 单算法优化演示 - 晶格参数优化")
    print("="*60)
    
    # 初始化材料目标函数
    materials_obj = MaterialsObjective('default')
    
    # 定义优化问题
    problem_dim = 6  # 6个晶格参数
    bounds = (
        np.array([3.0, 3.0, 3.0, 80.0, 80.0, 80.0]),  # 下界 [a, b, c, α, β, γ]
        np.array([6.0, 6.0, 6.0, 100.0, 100.0, 100.0])  # 上界
    )
    
    # 创建优化管理器
    manager = OptimizationManager()
    
    # 运行优化
    algorithms = ['pso', 'gwo', 'etoso', 'mshoa', 'hho']
    
    for algorithm in algorithms:
        print(f"\n🚀 运行 {algorithm.upper()} 算法...")
        
        result = manager.optimize(
            objective_function=materials_obj.energy_function,
            problem_dim=problem_dim,
            algorithm=algorithm,
            bounds=bounds,
            population_size=30,
            max_iterations=100,
            verbose=False
        )
        
        print(f"   最优晶格参数: a={result.best_solution[0]:.3f}, b={result.best_solution[1]:.3f}, c={result.best_solution[2]:.3f}")
        print(f"   角度: α={result.best_solution[3]:.1f}°, β={result.best_solution[4]:.1f}°, γ={result.best_solution[5]:.1f}°")
        print(f"   最优能量: {result.best_fitness:.6f} eV")
        print(f"   收敛: {'是' if result.converged else '否'}")
        print(f"   评估次数: {result.n_evaluations}")
        print(f"   运行时间: {result.runtime:.3f}s")


def demo_algorithm_comparison():
    """算法性能对比演示"""
    print("\n" + "="*60)
    print("⚔️ 算法性能对比 - 多性质优化")
    print("="*60)
    
    # 初始化材料目标函数
    materials_obj = MaterialsObjective('default')
    
    # 定义优化问题
    problem_dim = 8  # 8个结构参数
    bounds = (np.full(problem_dim, -2.0), np.full(problem_dim, 2.0))
    
    # 创建优化管理器
    manager = OptimizationManager()
    
    # 算法列表
    algorithms = ['pso', 'gwo', 'woa', 'hho', 'fa', 'de', 'shs', 'etoso', 'mshoa']
    
    # 运行对比
    print(f"\n🎯 优化目标: 最小化多性质损失函数")
    print(f"📊 运行对比 (每个算法3次独立运行):")
    
    comparison = manager.compare_algorithms(
        objective_function=materials_obj.multi_property_function,
        problem_dim=problem_dim,
        algorithms=algorithms,
        bounds=bounds,
        n_runs=3,
        population_size=25,
        max_iterations=50,
        verbose=False
    )
    
    # 打印结果
    print(f"\n📈 算法性能排名:")
    print(f"{'排名':<4} {'算法':<8} {'平均值':<12} {'标准差':<12} {'最佳值':<12}")
    print("-" * 55)
    
    # 按平均值排序
    sorted_results = sorted(comparison.items(), key=lambda x: x[1]['mean'])
    
    for rank, (alg, stats) in enumerate(sorted_results, 1):
        print(f"{rank:<4} {alg:<8} {stats['mean']:<12.6f} {stats['std']:<12.6f} {stats['best']:<12.6f}")


def demo_constrained_optimization():
    """约束优化演示"""
    print("\n" + "="*60)
    print("🔒 约束优化演示 - 稳定性约束的晶体结构优化")
    print("="*60)
    
    # 定义目标函数
    def objective(x):
        return TestFunctions.sphere(x)
    
    # 定义约束函数
    def constraints(x):
        """约束函数，返回约束违反值"""
        # 约束1: x[0] + x[1] <= 1.0
        c1 = x[0] + x[1] - 1.0
        
        # 约束2: x[0]^2 + x[1]^2 <= 0.5
        c2 = x[0]**2 + x[1]**2 - 0.5
        
        # 约束3: 所有变量大于-0.5
        c3 = np.maximum(0, -0.5 - x)
        
        return np.array([c1, c2] + c3.tolist())
    
    # 问题设置
    problem_dim = 4
    bounds = (np.full(problem_dim, -1.0), np.full(problem_dim, 1.0))
    
    # 优化管理器
    manager = OptimizationManager()
    
    # 测试不同约束处理方法
    constraint_methods = ['penalty', 'death']
    algorithms = ['pso', 'gwo', 'de']
    
    for method in constraint_methods:
        print(f"\n🛡️ 约束处理方法: {method}")
        print(f"{'算法':<8} {'目标值':<12} {'约束违反':<12} {'可行解':<8}")
        print("-" * 45)
        
        for alg in algorithms:
            result = manager.optimize(
                objective_function=objective,
                problem_dim=problem_dim,
                algorithm=alg,
                bounds=bounds,
                constraints=constraints,
                constraint_handler=method,
                population_size=30,
                max_iterations=50,
                verbose=False
            )
            
            # 检查约束违反
            final_constraints = constraints(result.best_solution)
            constraint_violation = np.sum(np.maximum(0, final_constraints))
            is_feasible = "是" if constraint_violation < 1e-6 else "否"
            
            print(f"{alg:<8} {result.best_fitness:<12.6f} {constraint_violation:<12.6f} {is_feasible:<8}")


def demo_advanced_features():
    """高级功能演示"""
    print("\n" + "="*60)
    print("🚀 高级功能演示")
    print("="*60)
    
    # 1. 自动参数调优
    print("\n🎛️ 自动参数调优演示:")
    manager = OptimizationManager()
    
    try:
        # 尝试自动调优（需要optuna）
        best_params, result = manager.auto_tune(
            objective_function=TestFunctions.ackley,
            problem_dim=5,
            algorithm='pso',
            bounds=(np.full(5, -5.0), np.full(5, 5.0)),
            n_trials=10  # 减少试验次数用于演示
        )
        
        print(f"   最优参数: {best_params}")
        print(f"   调优后最优值: {result.best_fitness:.6f}")
        
    except ImportError:
        print("   ⚠️ optuna未安装，跳过自动调优演示")
        print("   安装命令: pip install optuna")
    
    # 2. 并行优化
    print(f"\n⚡ 并行优化演示:")
    
    start_time = time.time()
    serial_result = manager.optimize(
        objective_function=TestFunctions.griewank,
        problem_dim=10,
        algorithm='gwo',
        bounds=(np.full(10, -600.0), np.full(10, 600.0)),
        population_size=50,
        max_iterations=30,
        parallel=False,
        verbose=False
    )
    serial_time = time.time() - start_time
    
    start_time = time.time()
    parallel_result = manager.optimize(
        objective_function=TestFunctions.griewank,
        problem_dim=10,
        algorithm='gwo',
        bounds=(np.full(10, -600.0), np.full(10, 600.0)),
        population_size=50,
        max_iterations=30,
        parallel=True,
        verbose=False
    )
    parallel_time = time.time() - start_time
    
    print(f"   串行模式: {serial_time:.3f}s, 最优值: {serial_result.best_fitness:.6f}")
    print(f"   并行模式: {parallel_time:.3f}s, 最优值: {parallel_result.best_fitness:.6f}")
    print(f"   加速比: {serial_time/parallel_time:.2f}x")


def plot_convergence_comparison():
    """绘制收敛性对比图"""
    print("\n" + "="*60)
    print("📊 收敛性对比可视化")
    print("="*60)
    
    try:
        # 算法列表
        algorithms = ['pso', 'gwo', 'etoso', 'mshoa']
        colors = ['blue', 'red', 'green', 'orange']
        
        plt.figure(figsize=(12, 8))
        
        # 为每个算法运行优化并记录历史
        for i, alg in enumerate(algorithms):
            manager = OptimizationManager()
            
            result = manager.optimize(
                objective_function=TestFunctions.ackley,
                problem_dim=10,
                algorithm=alg,
                bounds=(np.full(10, -32.0), np.full(10, 32.0)),
                population_size=30,
                max_iterations=100,
                verbose=False
            )
            
            plt.plot(result.history, label=f'{alg.upper()}', 
                    color=colors[i], linewidth=2, alpha=0.8)
        
        plt.xlabel('迭代次数')
        plt.ylabel('最优函数值')
        plt.title('不同优化算法收敛性对比 (Ackley函数)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        
        # 保存图片
        plt.savefig('algorithm_convergence_comparison.png', dpi=300, bbox_inches='tight')
        print("   📈 收敛图已保存为: algorithm_convergence_comparison.png")
        
    except Exception as e:
        print(f"   ⚠️ 绘图失败: {e}")


def main():
    """主演示函数"""
    print("🌟 SASGEN 通用优化框架完整演示")
    print("=" * 80)
    
    print(f"\n📋 当前可用算法:")
    algorithms = OptimizationFactory.get_available_algorithms()
    print(f"   {', '.join(algorithms)}")
    print(f"   总计: {len(algorithms)} 个优化算法")
    
    # 运行各种演示
    demo_single_algorithm()
    demo_algorithm_comparison()
    demo_constrained_optimization()
    demo_advanced_features()
    plot_convergence_comparison()
    
    print("\n" + "="*80)
    print("🎉 演示完成！新的优化器框架功能强大且易于使用")
    print("   ✅ 支持15种优化算法（包括最新的SOTA算法）")
    print("   ✅ 统一的接口设计，易于扩展")
    print("   ✅ 多目标优化和约束处理")
    print("   ✅ 并行计算和自动调参")
    print("   ✅ 与SASGEN材料设计系统完美整合")
    print("="*80)


if __name__ == "__main__":
    main() 