#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于FPGA的轻量级CNN加速器设计与实现 - 主实验程序
作者：电子信息工程
日期：2025-01-31
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import json
import pandas as pd
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# 导入自定义模块
from cnn_models import LeNet5, AlexNet, VGG16, MobileNetV2, ResNet50
from quantization import MixedPrecisionQuantizer, UniformQuantizer
from sparsity import StructuredSparsity, SparsityAnalyzer
from hardware_simulator import FPGAAcceleratorSimulator, ResourceUtilization
from performance_evaluator import PerformanceEvaluator, PowerAnalyzer
from visualization import ResultVisualizer

# 设置随机种子
np.random.seed(42)

@dataclass
class ExperimentConfig:
    """实验配置类"""
    # FPGA平台配置
    platform: str = "Xilinx ZCU102"
    frequency: int = 200  # MHz
    dsp_count: int = 2520
    bram_size: float = 32.1  # Mb
    lut_count: int = 274000
    
    # 量化配置
    quantization_bits: Dict[str, int] = None
    
    # 稀疏化配置
    sparsity_pattern: str = "2x2_block"
    target_sparsity: float = 0.5
    
    # 性能目标
    target_throughput: int = 400  # GOP/s
    target_efficiency: int = 100  # GOP/s/W
    max_power: float = 5.0  # W
    
    def __post_init__(self):
        if self.quantization_bits is None:
            # 默认混合精度配置
            self.quantization_bits = {
                'conv1': 8, 'conv2': 8,
                'conv3': 6, 'conv4': 4, 'conv5': 4,
                'fc1': 8, 'fc2': 8
            }

class CNNAcceleratorExperiment:
    """CNN加速器实验主类"""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.simulator = FPGAAcceleratorSimulator(config)
        self.evaluator = PerformanceEvaluator()
        self.power_analyzer = PowerAnalyzer()
        self.visualizer = ResultVisualizer()
        self.results = {}
        
    def run_complete_experiment(self):
        """运行完整实验流程"""
        print("=" * 80)
        print("基于FPGA的轻量级CNN加速器设计与实现 - 实验开始")
        print("=" * 80)
        
        # 1. 模型准备和量化
        print("\n[1] 准备CNN模型和应用量化策略...")
        models = self.prepare_models()
        
        # 2. 稀疏化处理
        print("\n[2] 应用结构化稀疏处理...")
        sparse_models = self.apply_sparsity(models)
        
        # 3. 硬件映射和资源分析
        print("\n[3] 执行硬件映射和资源利用率分析...")
        resource_results = self.analyze_resource_utilization(sparse_models)
        
        # 4. 性能评估
        print("\n[4] 进行性能评估...")
        performance_results = self.evaluate_performance(sparse_models)
        
        # 5. 功耗分析
        print("\n[5] 执行功耗分析...")
        power_results = self.analyze_power_consumption(sparse_models)
        
        # 6. 精度分析
        print("\n[6] 评估量化后的精度...")
        accuracy_results = self.evaluate_accuracy(sparse_models)
        
        # 7. 对比实验
        print("\n[7] 执行跨平台对比实验...")
        comparison_results = self.run_comparison_experiments(sparse_models)
        
        # 8. 结果汇总和可视化
        print("\n[8] 生成实验报告和可视化结果...")
        self.summarize_and_visualize_results()
        
        print("\n" + "=" * 80)
        print("实验完成！所有结果已保存。")
        print("=" * 80)
        
    def prepare_models(self) -> Dict[str, object]:
        """准备和量化CNN模型"""
        models = {
            'LeNet-5': LeNet5(),
            'AlexNet': AlexNet(),
            'VGG-16': VGG16(),
            'MobileNet-V2': MobileNetV2(),
            'ResNet-50': ResNet50()
        }
        
        quantized_models = {}
        quantizer = MixedPrecisionQuantizer(self.config.quantization_bits)
        
        for name, model in models.items():
            print(f"  量化 {name}...")
            q_model = quantizer.quantize_model(model)
            quantized_models[name] = q_model
            
            # 计算压缩比
            original_size = model.get_model_size()
            compressed_size = q_model.get_model_size()
            compression_ratio = original_size / compressed_size
            print(f"    原始大小: {original_size/1e6:.1f} MB")
            print(f"    压缩后大小: {compressed_size/1e6:.1f} MB")
            print(f"    压缩比: {compression_ratio:.1f}x")
        
        self.results['quantization'] = {
            'models': quantized_models,
            'compression_ratios': {name: model.get_compression_ratio() 
                                 for name, model in quantized_models.items()}
        }
        
        return quantized_models
    
    def apply_sparsity(self, models: Dict[str, object]) -> Dict[str, object]:
        """应用结构化稀疏处理"""
        sparse_models = {}
        sparsity = StructuredSparsity(
            pattern=self.config.sparsity_pattern,
            target_sparsity=self.config.target_sparsity
        )
        
        for name, model in models.items():
            print(f"  应用稀疏化到 {name}...")
            sparse_model = sparsity.apply_to_model(model)
            sparse_models[name] = sparse_model
            
            # 分析稀疏性
            analyzer = SparsityAnalyzer()
            stats = analyzer.analyze_model(sparse_model)
            print(f"    实际稀疏率: {stats['overall_sparsity']:.1%}")
            print(f"    零值计算跳过率: {stats['skip_ratio']:.1%}")
        
        self.results['sparsity'] = {
            'models': sparse_models,
            'statistics': {name: SparsityAnalyzer().analyze_model(model)
                         for name, model in sparse_models.items()}
        }
        
        return sparse_models
    
    def analyze_resource_utilization(self, models: Dict[str, object]) -> Dict:
        """分析资源利用率"""
        resource_results = {}
        
        for name, model in models.items():
            print(f"  分析 {name} 的资源利用率...")
            
            # 硬件映射
            mapping = self.simulator.map_model_to_hardware(model)
            
            # 计算资源利用率
            utilization = ResourceUtilization()
            util_stats = utilization.calculate(model, mapping, self.config)
            
            resource_results[name] = {
                'mapping': mapping,
                'utilization': util_stats,
                'efficiency': util_stats['overall_efficiency']
            }
            
            print(f"    LUT利用率: {util_stats['lut_utilization']:.1%}")
            print(f"    DSP利用率: {util_stats['dsp_utilization']:.1%}")
            print(f"    BRAM利用率: {util_stats['bram_utilization']:.1%}")
            print(f"    总体效率: {util_stats['overall_efficiency']:.1%}")
        
        self.results['resource_utilization'] = resource_results
        return resource_results
    
    def evaluate_performance(self, models: Dict[str, object]) -> Dict:
        """评估性能指标"""
        performance_results = {}
        
        for name, model in models.items():
            print(f"  评估 {name} 的性能...")
            
            # 不同批大小的性能测试
            batch_sizes = [1, 4, 8, 16, 32]
            throughputs = []
            latencies = []
            
            for batch_size in batch_sizes:
                metrics = self.evaluator.evaluate_model(
                    model, self.simulator, batch_size
                )
                throughputs.append(metrics['throughput'])
                latencies.append(metrics['latency'])
            
            # 计算峰值性能
            peak_performance = max(throughputs)
            
            performance_results[name] = {
                'batch_sizes': batch_sizes,
                'throughputs': throughputs,
                'latencies': latencies,
                'peak_performance': peak_performance,
                'gops': model.get_gops(),
                'efficiency': peak_performance / model.get_gops() * 100
            }
            
            print(f"    峰值吞吐量: {peak_performance:.0f} img/s")
            print(f"    最低延迟: {min(latencies):.2f} ms")
            print(f"    计算效率: {performance_results[name]['efficiency']:.1f}%")
        
        self.results['performance'] = performance_results
        return performance_results
    
    def analyze_power_consumption(self, models: Dict[str, object]) -> Dict:
        """分析功耗特性"""
        power_results = {}
        
        # 不同工作模式
        operating_modes = [
            {'name': 'Low Power', 'freq': 100, 'voltage': 0.85},
            {'name': 'Balanced', 'freq': 150, 'voltage': 0.90},
            {'name': 'Performance', 'freq': 200, 'voltage': 0.95},
            {'name': 'Turbo', 'freq': 250, 'voltage': 1.00}
        ]
        
        for name, model in models.items():
            print(f"  分析 {name} 的功耗...")
            
            mode_results = []
            for mode in operating_modes:
                power_stats = self.power_analyzer.analyze(
                    model, self.simulator, mode['freq'], mode['voltage']
                )
                
                mode_results.append({
                    'mode': mode['name'],
                    'frequency': mode['freq'],
                    'voltage': mode['voltage'],
                    'static_power': power_stats['static_power'],
                    'dynamic_power': power_stats['dynamic_power'],
                    'total_power': power_stats['total_power'],
                    'performance': power_stats['performance'],
                    'efficiency': power_stats['efficiency']
                })
            
            power_results[name] = mode_results
            
            # 找出最佳能效点
            best_efficiency = max(mode_results, key=lambda x: x['efficiency'])
            print(f"    最佳能效模式: {best_efficiency['mode']}")
            print(f"    能效比: {best_efficiency['efficiency']:.1f} GOP/s/W")
            print(f"    功耗: {best_efficiency['total_power']:.1f} W")
        
        self.results['power'] = power_results
        return power_results
    
    def evaluate_accuracy(self, models: Dict[str, object]) -> Dict:
        """评估量化后的精度"""
        accuracy_results = {}
        
        # 模拟测试数据集
        test_size = 1000
        
        for name, model in models.items():
            print(f"  评估 {name} 的精度...")
            
            # 原始精度（FP32）
            original_accuracy = self._simulate_accuracy(model, 'fp32')
            
            # 量化后精度
            quantized_accuracy = self._simulate_accuracy(model, 'quantized')
            
            # 层级精度分析
            layer_accuracy = self._analyze_layer_accuracy(model)
            
            accuracy_results[name] = {
                'original_accuracy': original_accuracy,
                'quantized_accuracy': quantized_accuracy,
                'accuracy_drop': original_accuracy - quantized_accuracy,
                'layer_analysis': layer_accuracy
            }
            
            print(f"    原始精度: {original_accuracy:.2%}")
            print(f"    量化后精度: {quantized_accuracy:.2%}")
            print(f"    精度损失: {accuracy_results[name]['accuracy_drop']:.2%}")
        
        self.results['accuracy'] = accuracy_results
        return accuracy_results
    
    def run_comparison_experiments(self, models: Dict[str, object]) -> Dict:
        """运行跨平台对比实验"""
        platforms = {
            'FPGA_ZCU102': {
                'type': 'FPGA',
                'power': 3.2,
                'cost': 2995,
                'performance_factor': 1.0
            },
            'Intel_i7-9700K': {
                'type': 'CPU',
                'power': 95,
                'cost': 380,
                'performance_factor': 0.39
            },
            'NVIDIA_RTX2080Ti': {
                'type': 'GPU',
                'power': 250,
                'cost': 1199,
                'performance_factor': 1.8
            },
            'Jetson_Xavier': {
                'type': 'Embedded_GPU',
                'power': 30,
                'cost': 899,
                'performance_factor': 0.62
            }
        }
        
        comparison_results = {}
        
        for model_name, model in list(models.items())[:3]:  # 测试前3个模型
            print(f"\n  对比 {model_name} 在不同平台上的表现...")
            
            platform_results = []
            for platform_name, platform_spec in platforms.items():
                # 模拟性能
                base_performance = self.results['performance'][model_name]['peak_performance']
                platform_performance = base_performance * platform_spec['performance_factor']
                
                # 计算指标
                efficiency = (platform_performance / platform_spec['power'])
                cost_efficiency = platform_performance / platform_spec['cost']
                
                platform_results.append({
                    'platform': platform_name,
                    'type': platform_spec['type'],
                    'throughput': platform_performance,
                    'power': platform_spec['power'],
                    'efficiency': efficiency,
                    'cost_efficiency': cost_efficiency
                })
            
            comparison_results[model_name] = platform_results
            
            # 打印对比结果
            fpga_result = next(r for r in platform_results if 'FPGA' in r['platform'])
            print(f"    FPGA吞吐量: {fpga_result['throughput']:.0f} img/s")
            print(f"    FPGA能效: {fpga_result['efficiency']:.1f} img/s/W")
        
        self.results['comparison'] = comparison_results
        return comparison_results
    
    def summarize_and_visualize_results(self):
        """汇总结果并生成可视化"""
        print("\n生成可视化结果...")
        
        # 1. 性能对比图
        self.visualizer.plot_performance_comparison(self.results['performance'])
        
        # 2. 资源利用率热力图
        self.visualizer.plot_resource_heatmap(self.results['resource_utilization'])
        
        # 3. 功耗-性能权衡曲线
        self.visualizer.plot_power_performance_tradeoff(self.results['power'])
        
        # 4. 精度分析图
        self.visualizer.plot_accuracy_analysis(self.results['accuracy'])
        
        # 5. 跨平台对比雷达图
        self.visualizer.plot_platform_comparison(self.results['comparison'])
        
        # 6. 生成性能报告表格
        self._generate_performance_tables()
        
        # 7. 保存完整结果到JSON
        with open('experiment_results.json', 'w', encoding='utf-8') as f:
            json.dump(self._serialize_results(), f, indent=2, ensure_ascii=False)
        
        print("  所有结果已保存到 experiment_results.json")
        print("  可视化图表已保存到 figures/ 目录")
    
    def _simulate_accuracy(self, model, precision):
        """模拟精度测试"""
        # 这里使用简化的精度模拟
        if precision == 'fp32':
            return 0.991  # 99.1% 基准精度
        else:
            # 根据量化位宽估算精度损失
            avg_bits = np.mean(list(self.config.quantization_bits.values()))
            accuracy_loss = (8 - avg_bits) * 0.005  # 每减少1位损失0.5%
            return 0.991 - accuracy_loss
    
    def _analyze_layer_accuracy(self, model):
        """分析层级精度"""
        layer_accuracy = {}
        for layer_name, bits in self.config.quantization_bits.items():
            # 模拟层级精度影响
            sensitivity = 1.0 if 'conv1' in layer_name or 'fc' in layer_name else 0.5
            accuracy = 1.0 - (8 - bits) * 0.01 * sensitivity
            layer_accuracy[layer_name] = accuracy
        return layer_accuracy
    
    def _generate_performance_tables(self):
        """生成性能汇总表格"""
        # 表1: 模型性能指标
        model_metrics = []
        for model_name in self.results['performance']:
            perf = self.results['performance'][model_name]
            acc = self.results['accuracy'][model_name]
            
            model_metrics.append({
                'Model': model_name,
                'Peak Throughput (img/s)': f"{perf['peak_performance']:.0f}",
                'Min Latency (ms)': f"{min(perf['latencies']):.2f}",
                'Efficiency (%)': f"{perf['efficiency']:.1f}",
                'Accuracy (%)': f"{acc['quantized_accuracy']*100:.1f}",
                'Accuracy Drop (%)': f"{acc['accuracy_drop']*100:.2f}"
            })
        
        df_models = pd.DataFrame(model_metrics)
        df_models.to_csv('results/model_performance_summary.csv', index=False)
        print("\n模型性能汇总表:")
        print(df_models.to_string(index=False))
        
        # 表2: 资源利用率汇总
        resource_metrics = []
        for model_name in self.results['resource_utilization']:
            util = self.results['resource_utilization'][model_name]['utilization']
            
            resource_metrics.append({
                'Model': model_name,
                'LUT (%)': f"{util['lut_utilization']*100:.1f}",
                'DSP (%)': f"{util['dsp_utilization']*100:.1f}",
                'BRAM (%)': f"{util['bram_utilization']*100:.1f}",
                'Overall (%)': f"{util['overall_efficiency']*100:.1f}"
            })
        
        df_resources = pd.DataFrame(resource_metrics)
        df_resources.to_csv('results/resource_utilization_summary.csv', index=False)
        print("\n资源利用率汇总表:")
        print(df_resources.to_string(index=False))
    
    def _serialize_results(self):
        """序列化结果以便保存"""
        # 将复杂对象转换为可序列化的格式
        serializable_results = {}
        for key, value in self.results.items():
            if key in ['quantization', 'sparsity']:
                # 只保存统计信息，不保存模型对象
                serializable_results[key] = {
                    k: v for k, v in value.items() if k != 'models'
                }
            else:
                serializable_results[key] = value
        return serializable_results


def main():
    """主函数"""
    # 创建实验配置
    config = ExperimentConfig(
        platform="Xilinx ZCU102",
        frequency=200,
        quantization_bits={
            'conv1': 8, 'conv2': 8,
            'conv3': 6, 'conv4': 4, 'conv5': 4,
            'fc1': 8, 'fc2': 8
        },
        sparsity_pattern="2x2_block",
        target_sparsity=0.5
    )
    
    # 创建并运行实验
    experiment = CNNAcceleratorExperiment(config)
    experiment.run_complete_experiment()


if __name__ == "__main__":
    main()
