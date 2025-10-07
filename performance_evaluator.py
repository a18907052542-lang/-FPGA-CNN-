"""
性能评估和功耗分析模块
评估CNN加速器的性能指标和功耗特性
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import time

class PerformanceEvaluator:
    """性能评估器"""
    
    def __init__(self):
        self.metrics = {}
        
    def evaluate_model(self, model, simulator, batch_size: int = 1) -> Dict:
        """评估模型性能"""
        # 获取硬件映射
        mapping = simulator.current_mapping
        if mapping is None:
            mapping = simulator.map_model_to_hardware(model)
        
        # 逐层评估
        layer_results = []
        total_cycles = 0
        total_latency = 0
        
        for layer in model.layers:
            layer_perf = simulator.simulate_layer_execution(layer, mapping)
            layer_results.append(layer_perf)
            
            total_cycles += layer_perf['cycles']
            total_latency += layer_perf['latency']
        
        # 计算整体指标
        throughput = batch_size / total_latency  # images/s
        
        # 计算有效GOP/s
        total_gops = model.get_gops()
        effective_gops = total_gops / total_latency
        
        # 计算效率
        peak_gops = self._calculate_peak_performance(simulator.config)
        efficiency = effective_gops / peak_gops
        
        metrics = {
            'batch_size': batch_size,
            'total_cycles': total_cycles,
            'latency': total_latency * 1000,  # 转换为ms
            'throughput': throughput,
            'gops': effective_gops,
            'efficiency': efficiency,
            'layer_breakdown': layer_results
        }
        
        return metrics
    
    def _calculate_peak_performance(self, config) -> float:
        """计算理论峰值性能 (GOP/s)"""
        # 假设每个DSP每周期可以完成2个操作（乘法和加法）
        ops_per_dsp_per_cycle = 2
        
        # 峰值性能 = DSP数量 × 每DSP操作数 × 频率
        peak_gops = (config.dsp_count * ops_per_dsp_per_cycle * 
                    config.frequency * 1e6) / 1e9
        
        return peak_gops
    
    def benchmark_models(self, models: Dict, simulator, 
                        batch_sizes: List[int] = [1, 4, 8, 16, 32]) -> Dict:
        """对多个模型进行基准测试"""
        benchmark_results = {}
        
        for model_name, model in models.items():
            print(f"  基准测试 {model_name}...")
            model_results = []
            
            for batch_size in batch_sizes:
                metrics = self.evaluate_model(model, simulator, batch_size)
                model_results.append(metrics)
            
            benchmark_results[model_name] = {
                'batch_results': model_results,
                'best_throughput': max(r['throughput'] for r in model_results),
                'best_efficiency': max(r['efficiency'] for r in model_results),
                'latency_range': (
                    min(r['latency'] for r in model_results),
                    max(r['latency'] for r in model_results)
                )
            }
        
        return benchmark_results
    
    def analyze_bottlenecks(self, model, simulator) -> Dict:
        """分析性能瓶颈"""
        mapping = simulator.current_mapping
        if mapping is None:
            mapping = simulator.map_model_to_hardware(model)
        
        bottlenecks = {
            'compute_bound_layers': [],
            'memory_bound_layers': [],
            'efficiency_by_layer_type': {},
            'optimization_suggestions': []
        }
        
        # 分析每层的瓶颈
        for layer in model.layers:
            perf = simulator.simulate_layer_execution(layer, mapping)
            
            # 判断是计算瓶颈还是内存瓶颈
            if perf['utilization'] > 0.8:
                bottlenecks['compute_bound_layers'].append(layer.name)
            elif perf['memory_access']['bandwidth_requirement'] > 20:  # GB/s
                bottlenecks['memory_bound_layers'].append(layer.name)
        
        # 按层类型统计效率
        layer_types = {}
        for layer in model.layers:
            if layer.type not in layer_types:
                layer_types[layer.type] = []
            
            perf = simulator.simulate_layer_execution(layer, mapping)
            layer_types[layer.type].append(perf['utilization'])
        
        for layer_type, utils in layer_types.items():
            bottlenecks['efficiency_by_layer_type'][layer_type] = np.mean(utils)
        
        # 生成优化建议
        if len(bottlenecks['memory_bound_layers']) > len(bottlenecks['compute_bound_layers']):
            bottlenecks['optimization_suggestions'].append(
                "考虑增加片上存储或优化数据重用策略"
            )
        
        if bottlenecks['efficiency_by_layer_type'].get('FC', 1.0) < 0.5:
            bottlenecks['optimization_suggestions'].append(
                "全连接层效率低，考虑使用专用的矩阵乘法单元"
            )
        
        return bottlenecks

class PowerAnalyzer:
    """功耗分析器"""
    
    def __init__(self):
        # 功耗模型参数
        self.power_model = {
            'dsp_dynamic': 0.5e-3,  # W per DSP at 1GHz
            'lut_dynamic': 5e-6,    # W per LUT at 1GHz
            'bram_dynamic': 0.1e-3, # W per BRAM at 1GHz
            'static_base': 0.3,     # W
            'voltage_scaling': 2.0  # 电压平方关系
        }
        
    def analyze(self, model, simulator, frequency: int, voltage: float) -> Dict:
        """分析功耗特性"""
        # 获取资源利用率
        mapping = simulator.current_mapping
        if mapping is None:
            mapping = simulator.map_model_to_hardware(model)
        
        resource_util = ResourceUtilization()
        util_stats = resource_util.calculate(model, mapping, simulator.config)
        
        # 计算静态功耗
        static_power = self._calculate_static_power(voltage)
        
        # 计算动态功耗
        dynamic_power = self._calculate_dynamic_power(
            util_stats, frequency, voltage
        )
        
        # 计算性能
        evaluator = PerformanceEvaluator()
        perf_metrics = evaluator.evaluate_model(model, simulator)
        
        # 计算能效
        total_power = static_power + dynamic_power
        efficiency = perf_metrics['gops'] / total_power  # GOP/s/W
        
        return {
            'static_power': static_power,
            'dynamic_power': dynamic_power,
            'total_power': total_power,
            'performance': perf_metrics['gops'],
            'efficiency': efficiency,
            'power_breakdown': self._get_power_breakdown(
                util_stats, frequency, voltage
            )
        }
    
    def _calculate_static_power(self, voltage: float) -> float:
        """计算静态功耗"""
        # 静态功耗与电压成正比
        return self.power_model['static_base'] * voltage
    
    def _calculate_dynamic_power(self, util_stats: Dict, 
                               frequency: int, voltage: float) -> float:
        """计算动态功耗"""
        # P_dynamic = α × C × V² × f
        freq_ghz = frequency / 1000.0
        voltage_factor = voltage ** self.power_model['voltage_scaling']
        
        # DSP功耗
        dsp_power = (util_stats['dsp_count'] * 
                    self.power_model['dsp_dynamic'] * 
                    freq_ghz * voltage_factor)
        
        # LUT功耗
        lut_power = (util_stats['lut_count'] * 
                    self.power_model['lut_dynamic'] * 
                    freq_ghz * voltage_factor)
        
        # BRAM功耗
        bram_power = (util_stats['bram_count'] * 
                     self.power_model['bram_dynamic'] * 
                     freq_ghz * voltage_factor)
        
        # 其他功耗（互连、IO等）
        other_power = (dsp_power + lut_power + bram_power) * 0.2
        
        total_dynamic = dsp_power + lut_power + bram_power + other_power
        
        return total_dynamic
    
    def _get_power_breakdown(self, util_stats: Dict, 
                           frequency: int, voltage: float) -> Dict:
        """获取功耗分解"""
        freq_ghz = frequency / 1000.0
        voltage_factor = voltage ** self.power_model['voltage_scaling']
        
        breakdown = {
            'Logic': util_stats['lut_count'] * self.power_model['lut_dynamic'] * 
                    freq_ghz * voltage_factor,
            'DSP': util_stats['dsp_count'] * self.power_model['dsp_dynamic'] * 
                  freq_ghz * voltage_factor,
            'BRAM': util_stats['bram_count'] * self.power_model['bram_dynamic'] * 
                   freq_ghz * voltage_factor,
            'Routing': 0.0,  # 将在下面计算
            'IO': 0.02  # 固定值
        }
        
        # 路由功耗约占其他功耗的15%
        breakdown['Routing'] = sum(breakdown.values()) * 0.15
        
        return breakdown
    
    def power_performance_sweep(self, model, simulator, 
                              freq_range: List[int] = [100, 150, 200, 250],
                              voltage_range: List[float] = [0.85, 0.9, 0.95, 1.0]) -> Dict:
        """功耗-性能扫描分析"""
        results = []
        
        for freq, volt in zip(freq_range, voltage_range):
            power_stats = self.analyze(model, simulator, freq, volt)
            
            results.append({
                'frequency': freq,
                'voltage': volt,
                'power': power_stats['total_power'],
                'performance': power_stats['performance'],
                'efficiency': power_stats['efficiency']
            })
        
        # 找出最优工作点
        best_efficiency = max(results, key=lambda x: x['efficiency'])
        best_performance = max(results, key=lambda x: x['performance'])
        
        return {
            'sweep_results': results,
            'best_efficiency_point': best_efficiency,
            'best_performance_point': best_performance,
            'pareto_frontier': self._find_pareto_frontier(results)
        }
    
    def _find_pareto_frontier(self, results: List[Dict]) -> List[Dict]:
        """找出帕累托前沿"""
        pareto_frontier = []
        
        for point in results:
            is_dominated = False
            
            for other in results:
                if (other['performance'] >= point['performance'] and 
                    other['power'] <= point['power'] and
                    (other['performance'] > point['performance'] or 
                     other['power'] < point['power'])):
                    is_dominated = True
                    break
            
            if not is_dominated:
                pareto_frontier.append(point)
        
        # 按性能排序
        pareto_frontier.sort(key=lambda x: x['performance'])
        
        return pareto_frontier
    
    def thermal_analysis(self, power_stats: Dict, ambient_temp: float = 25.0) -> Dict:
        """热分析"""
        # 简化的热模型
        thermal_resistance = 5.0  # °C/W (典型的散热器)
        
        # 计算温升
        temp_rise = power_stats['total_power'] * thermal_resistance
        
        # 计算结温
        junction_temp = ambient_temp + temp_rise
        
        # 热点分析
        hotspot_temp = junction_temp + 10  # 假设热点温度高10°C
        
        return {
            'ambient_temperature': ambient_temp,
            'junction_temperature': junction_temp,
            'hotspot_temperature': hotspot_temp,
            'temperature_rise': temp_rise,
            'thermal_margin': 85.0 - junction_temp,  # 85°C是典型的最大结温
            'requires_active_cooling': junction_temp > 70.0
        }

class LatencyProfiler:
    """延迟分析器"""
    
    def profile_model(self, model, simulator) -> Dict:
        """分析模型的延迟特性"""
        mapping = simulator.current_mapping
        if mapping is None:
            mapping = simulator.map_model_to_hardware(model)
        
        layer_latencies = []
        cumulative_latency = 0
        
        for layer in model.layers:
            perf = simulator.simulate_layer_execution(layer, mapping)
            
            layer_info = {
                'name': layer.name,
                'type': layer.type,
                'latency_ms': perf['latency'] * 1000,
                'cumulative_ms': cumulative_latency + perf['latency'] * 1000,
                'percentage': 0  # 将在后面计算
            }
            
            cumulative_latency += perf['latency'] * 1000
            layer_latencies.append(layer_info)
        
        # 计算每层延迟占比
        total_latency = cumulative_latency
        for layer_info in layer_latencies:
            layer_info['percentage'] = (layer_info['latency_ms'] / 
                                      total_latency * 100)
        
        # 找出关键路径
        critical_path = self._find_critical_path(layer_latencies)
        
        return {
            'total_latency_ms': total_latency,
            'layer_breakdown': layer_latencies,
            'critical_path': critical_path,
            'optimization_potential': self._estimate_optimization_potential(
                layer_latencies
            )
        }
    
    def _find_critical_path(self, layer_latencies: List[Dict]) -> List[str]:
        """找出延迟最大的层（关键路径）"""
        # 按延迟排序
        sorted_layers = sorted(layer_latencies, 
                             key=lambda x: x['latency_ms'], 
                             reverse=True)
        
        # 返回前5个最慢的层
        return [layer['name'] for layer in sorted_layers[:5]]
    
    def _estimate_optimization_potential(self, layer_latencies: List[Dict]) -> Dict:
        """估算优化潜力"""
        # 计算不同类型层的延迟分布
        type_latencies = {}
        for layer in layer_latencies:
            layer_type = layer['type']
            if layer_type not in type_latencies:
                type_latencies[layer_type] = []
            type_latencies[layer_type].append(layer['latency_ms'])
        
        # 分析每种类型的优化潜力
        optimization_potential = {}
        for layer_type, latencies in type_latencies.items():
            mean_latency = np.mean(latencies)
            std_latency = np.std(latencies)
            
            # 如果标准差大，说明有优化空间
            if std_latency > mean_latency * 0.3:
                potential = "High"
            elif std_latency > mean_latency * 0.1:
                potential = "Medium"
            else:
                potential = "Low"
            
            optimization_potential[layer_type] = {
                'potential': potential,
                'mean_latency_ms': mean_latency,
                'std_latency_ms': std_latency,
                'total_latency_ms': sum(latencies)
            }
        
        return optimization_potential

from .hardware_simulator import ResourceUtilization
