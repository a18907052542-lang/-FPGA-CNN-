"""
FPGA硬件模拟器模块
模拟FPGA加速器的硬件行为和资源利用
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import math

@dataclass
class HardwareMapping:
    """硬件映射配置"""
    pe_array_size: Tuple[int, int]  # PE阵列大小 (行, 列)
    parallel_factor: Dict[str, int]  # 并行因子
    memory_allocation: Dict[str, int]  # 内存分配
    pipeline_depth: int  # 流水线深度
    
@dataclass
class MemoryHierarchy:
    """存储层次结构"""
    register: int = 1024  # 寄存器 (字节)
    l1_cache: int = 64 * 1024  # L1缓存 64KB
    l2_cache: int = 512 * 1024  # L2缓存 512KB
    on_chip_ram: int = 4 * 1024 * 1024  # 片上RAM 4MB
    ddr_bandwidth: float = 25.6  # DDR带宽 GB/s
    
    def get_bandwidth(self, level: str) -> float:
        """获取各级存储带宽 (GB/s)"""
        bandwidth_map = {
            'register': 1600,  # 1.6 TB/s
            'l1_cache': 800,
            'l2_cache': 400,
            'on_chip_ram': 100,
            'ddr': 25.6
        }
        return bandwidth_map.get(level, 25.6)

class FPGAAcceleratorSimulator:
    """FPGA加速器模拟器"""
    
    def __init__(self, config):
        self.config = config
        self.memory = MemoryHierarchy()
        self.current_mapping = None
        self.resource_usage = {
            'lut': 0,
            'ff': 0,
            'bram': 0,
            'dsp': 0,
            'uram': 0
        }
        
    def map_model_to_hardware(self, model) -> HardwareMapping:
        """将模型映射到硬件"""
        # 分析模型特征
        model_stats = self._analyze_model(model)
        
        # 确定PE阵列大小
        pe_array_size = self._determine_pe_array_size(model_stats)
        
        # 计算并行因子
        parallel_factor = self._calculate_parallel_factors(model_stats, pe_array_size)
        
        # 分配内存
        memory_allocation = self._allocate_memory(model_stats)
        
        # 确定流水线深度
        pipeline_depth = self._determine_pipeline_depth(model_stats)
        
        mapping = HardwareMapping(
            pe_array_size=pe_array_size,
            parallel_factor=parallel_factor,
            memory_allocation=memory_allocation,
            pipeline_depth=pipeline_depth
        )
        
        self.current_mapping = mapping
        return mapping
    
    def _analyze_model(self, model) -> Dict:
        """分析模型特征"""
        stats = {
            'total_params': sum(l.params for l in model.layers),
            'total_flops': sum(l.flops for l in model.layers),
            'max_layer_params': max(l.params for l in model.layers),
            'max_layer_flops': max(l.flops for l in model.layers),
            'conv_layers': sum(1 for l in model.layers if l.type == "Conv2D"),
            'fc_layers': sum(1 for l in model.layers if l.type == "FC"),
            'layer_shapes': [(l.input_shape, l.output_shape) for l in model.layers]
        }
        return stats
    
    def _determine_pe_array_size(self, model_stats: Dict) -> Tuple[int, int]:
        """确定PE阵列大小"""
        # 基于DSP数量确定PE阵列大小
        available_dsps = self.config.dsp_count
        
        # 每个PE需要1个DSP（用于MAC运算）
        total_pes = min(available_dsps // 2, 256)  # 预留一半DSP用于其他运算
        
        # 确定阵列形状（尽量接近正方形）
        array_size = int(math.sqrt(total_pes))
        
        # 调整为2的幂次方便于硬件实现
        if array_size <= 4:
            return (4, 4)
        elif array_size <= 8:
            return (8, 8)
        elif array_size <= 16:
            return (16, 16)
        else:
            return (16, 16)  # 最大16x16
    
    def _calculate_parallel_factors(self, model_stats: Dict, 
                                  pe_array_size: Tuple[int, int]) -> Dict[str, int]:
        """计算各维度的并行因子"""
        rows, cols = pe_array_size
        
        # 基于PE阵列大小分配并行度
        parallel_factors = {
            'input_channel': min(cols, 16),
            'output_channel': min(rows, 16),
            'kernel_size': 1,  # 通常不并行化
            'input_height': 1,
            'input_width': 1,
            'batch': 1
        }
        
        return parallel_factors
    
    def _allocate_memory(self, model_stats: Dict) -> Dict[str, int]:
        """分配片上存储"""
        total_bram = int(self.config.bram_size * 1024 * 1024 / 8)  # 转换为字节
        
        # 分配策略：权重 40%, 激活值 40%, 中间结果 20%
        memory_allocation = {
            'weights': int(total_bram * 0.4),
            'activations': int(total_bram * 0.4),
            'intermediate': int(total_bram * 0.2)
        }
        
        return memory_allocation
    
    def _determine_pipeline_depth(self, model_stats: Dict) -> int:
        """确定流水线深度"""
        # 基于模型复杂度确定流水线深度
        if model_stats['conv_layers'] > 10:
            return 8  # 深层网络使用更深的流水线
        elif model_stats['conv_layers'] > 5:
            return 6
        else:
            return 4
    
    def simulate_layer_execution(self, layer, mapping: HardwareMapping) -> Dict:
        """模拟层的执行"""
        # 计算执行周期
        if layer.type == "Conv2D":
            cycles = self._simulate_conv_layer(layer, mapping)
        elif layer.type == "FC":
            cycles = self._simulate_fc_layer(layer, mapping)
        else:
            cycles = self._simulate_other_layer(layer, mapping)
        
        # 计算延迟
        latency = cycles / (self.config.frequency * 1e6)  # 秒
        
        # 计算吞吐量
        throughput = layer.flops / latency / 1e9  # GOP/s
        
        return {
            'cycles': cycles,
            'latency': latency,
            'throughput': throughput,
            'memory_access': self._calculate_memory_access(layer),
            'utilization': self._calculate_utilization(layer, mapping)
        }
    
    def _simulate_conv_layer(self, layer, mapping: HardwareMapping) -> int:
        """模拟卷积层执行"""
        # 获取层参数
        out_h, out_w = layer.output_shape[1], layer.output_shape[2]
        
        # 计算总操作数
        total_ops = layer.flops
        
        # 计算并行执行的操作数
        pe_rows, pe_cols = mapping.pe_array_size
        parallel_ops = pe_rows * pe_cols
        
        # 考虑并行因子
        effective_parallel = parallel_ops * mapping.parallel_factor['output_channel']
        
        # 计算所需周期
        compute_cycles = total_ops // effective_parallel
        
        # 添加内存访问开销
        memory_cycles = self._calculate_memory_cycles(layer)
        
        # 考虑流水线效率
        pipeline_efficiency = 0.85  # 85%的流水线效率
        
        total_cycles = int((compute_cycles + memory_cycles) / pipeline_efficiency)
        
        return total_cycles
    
    def _simulate_fc_layer(self, layer, mapping: HardwareMapping) -> int:
        """模拟全连接层执行"""
        # 全连接层通常受内存带宽限制
        total_ops = layer.flops
        
        pe_rows, pe_cols = mapping.pe_array_size
        parallel_ops = pe_rows * pe_cols
        
        # FC层的并行度通常较低
        effective_parallel = min(parallel_ops, layer.out_features)
        
        compute_cycles = total_ops // effective_parallel
        memory_cycles = self._calculate_memory_cycles(layer) * 2  # FC层内存访问更密集
        
        total_cycles = compute_cycles + memory_cycles
        
        return total_cycles
    
    def _simulate_other_layer(self, layer, mapping: HardwareMapping) -> int:
        """模拟其他层（如池化层）"""
        # 池化层等通常很快
        return layer.flops // 100  # 简化计算
    
    def _calculate_memory_cycles(self, layer) -> int:
        """计算内存访问周期"""
        # 估算数据量
        if layer.type == "Conv2D":
            input_data = np.prod(layer.input_shape) * 4  # 假设FP32
            output_data = np.prod(layer.output_shape) * 4
            weight_data = layer.params * 4
            
            total_data = input_data + output_data + weight_data
        else:
            total_data = layer.params * 8  # 输入+输出
        
        # 根据数据量和带宽计算周期
        bandwidth_bytes_per_cycle = self.memory.ddr_bandwidth * 1e9 / (self.config.frequency * 1e6)
        
        memory_cycles = int(total_data / bandwidth_bytes_per_cycle)
        
        return memory_cycles
    
    def _calculate_memory_access(self, layer) -> Dict:
        """计算内存访问模式"""
        if layer.type == "Conv2D":
            # 计算数据重用率
            kernel_size = layer.kernel_size
            input_h, input_w = layer.input_shape[1], layer.input_shape[2]
            output_h, output_w = layer.output_shape[1], layer.output_shape[2]
            
            unique_access = input_h * input_w
            total_access = output_h * output_w * kernel_size * kernel_size
            
            reuse_rate = 1 - (unique_access / total_access)
        else:
            reuse_rate = 0.0
        
        return {
            'data_reuse_rate': reuse_rate,
            'bandwidth_requirement': self._estimate_bandwidth_requirement(layer),
            'cache_hit_rate': self._estimate_cache_hit_rate(layer)
        }
    
    def _calculate_utilization(self, layer, mapping: HardwareMapping) -> float:
        """计算资源利用率"""
        if layer.type == "Conv2D":
            # 基于并行度和PE阵列大小计算利用率
            pe_rows, pe_cols = mapping.pe_array_size
            total_pes = pe_rows * pe_cols
            
            # 考虑数据依赖和访存瓶颈
            compute_bound_util = min(layer.out_channels / pe_rows, 1.0)
            memory_bound_util = self._estimate_memory_utilization(layer)
            
            utilization = min(compute_bound_util, memory_bound_util) * 0.85
        else:
            utilization = 0.6  # FC层通常利用率较低
        
        return utilization
    
    def _estimate_bandwidth_requirement(self, layer) -> float:
        """估算带宽需求 (GB/s)"""
        # 简化计算：基于层的数据量和目标吞吐量
        data_per_op = 3 * 4  # 2个输入 + 1个输出，FP32
        ops_per_second = layer.flops / 0.001  # 假设1ms延迟
        
        bandwidth_gb_s = data_per_op * ops_per_second / 1e9
        
        return bandwidth_gb_s
    
    def _estimate_cache_hit_rate(self, layer) -> float:
        """估算缓存命中率"""
        if layer.type == "Conv2D":
            # 卷积层通常有较好的局部性
            if layer.kernel_size <= 3:
                return 0.9  # 小卷积核有更好的局部性
            else:
                return 0.7
        else:
            return 0.5  # FC层局部性较差

class ResourceUtilization:
    """资源利用率计算器"""
    
    def calculate(self, model, mapping: HardwareMapping, config) -> Dict:
        """计算资源利用率"""
        # 计算各类资源使用量
        lut_usage = self._calculate_lut_usage(model, mapping)
        dsp_usage = self._calculate_dsp_usage(model, mapping)
        bram_usage = self._calculate_bram_usage(model, mapping)
        
        # 计算利用率
        utilization = {
            'lut_count': lut_usage,
            'lut_utilization': lut_usage / config.lut_count,
            'dsp_count': dsp_usage,
            'dsp_utilization': dsp_usage / config.dsp_count,
            'bram_count': bram_usage,
            'bram_utilization': bram_usage / (config.bram_size * 1024 * 1024 / 36),  # 36Kb BRAM块
            'overall_efficiency': 0.0
        }
        
        # 计算整体效率
        utilization['overall_efficiency'] = np.mean([
            utilization['lut_utilization'],
            utilization['dsp_utilization'],
            utilization['bram_utilization']
        ])
        
        return utilization
    
    def _calculate_lut_usage(self, model, mapping: HardwareMapping) -> int:
        """计算LUT使用量"""
        # 控制逻辑
        control_luts = 10000
        
        # 数据通路
        pe_rows, pe_cols = mapping.pe_array_size
        datapath_luts = pe_rows * pe_cols * 500  # 每个PE约500个LUT
        
        # 互连网络
        interconnect_luts = pe_rows * pe_cols * 200
        
        # 存储控制
        memory_luts = 5000
        
        total_luts = control_luts + datapath_luts + interconnect_luts + memory_luts
        
        return total_luts
    
    def _calculate_dsp_usage(self, model, mapping: HardwareMapping) -> int:
        """计算DSP使用量"""
        pe_rows, pe_cols = mapping.pe_array_size
        
        # 每个PE使用1-2个DSP
        pe_dsps = pe_rows * pe_cols * 1.5
        
        # 额外的DSP用于特殊运算
        extra_dsps = 50
        
        return int(pe_dsps + extra_dsps)
    
    def _calculate_bram_usage(self, model, mapping: HardwareMapping) -> int:
        """计算BRAM使用量（36Kb块数）"""
        # 权重存储
        weight_storage = sum(l.params * 4 for l in model.layers if l.type in ["Conv2D", "FC"])
        weight_brams = weight_storage // (36 * 1024 / 8)
        
        # 激活值缓存
        max_activation_size = max(np.prod(l.output_shape) * 4 for l in model.layers)
        activation_brams = max_activation_size // (36 * 1024 / 8)
        
        # 中间结果缓存
        intermediate_brams = 100
        
        total_brams = weight_brams + activation_brams + intermediate_brams
        
        return int(total_brams)
