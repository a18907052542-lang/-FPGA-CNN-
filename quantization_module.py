"""
量化策略实现模块
包含混合精度量化和统一量化等策略
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import copy

@dataclass
class QuantizationConfig:
    """量化配置"""
    bits: int
    scale: float
    zero_point: int
    signed: bool = True
    
    @property
    def qmin(self):
        if self.signed:
            return -(2 ** (self.bits - 1))
        return 0
    
    @property
    def qmax(self):
        if self.signed:
            return 2 ** (self.bits - 1) - 1
        return 2 ** self.bits - 1

class Quantizer:
    """量化器基类"""
    
    def quantize(self, tensor: np.ndarray, config: QuantizationConfig) -> np.ndarray:
        """量化张量"""
        # 计算量化值
        q_tensor = np.round(tensor / config.scale + config.zero_point)
        
        # 截断到量化范围
        q_tensor = np.clip(q_tensor, config.qmin, config.qmax)
        
        return q_tensor.astype(np.int8)
    
    def dequantize(self, q_tensor: np.ndarray, config: QuantizationConfig) -> np.ndarray:
        """反量化"""
        return config.scale * (q_tensor.astype(np.float32) - config.zero_point)
    
    def calculate_scale_zero_point(self, tensor: np.ndarray, bits: int, 
                                  signed: bool = True) -> Tuple[float, int]:
        """计算缩放因子和零点"""
        if signed:
            qmin = -(2 ** (bits - 1))
            qmax = 2 ** (bits - 1) - 1
        else:
            qmin = 0
            qmax = 2 ** bits - 1
        
        # 获取张量的最小值和最大值
        min_val = np.min(tensor)
        max_val = np.max(tensor)
        
        # 计算缩放因子
        scale = (max_val - min_val) / (qmax - qmin)
        
        # 计算零点
        zero_point = qmin - min_val / scale
        zero_point = np.round(zero_point).astype(int)
        zero_point = np.clip(zero_point, qmin, qmax)
        
        return scale, zero_point

class MixedPrecisionQuantizer:
    """混合精度量化器"""
    
    def __init__(self, bit_config: Dict[str, int]):
        """
        bit_config: 每层的位宽配置，如 {'conv1': 8, 'conv2': 6, ...}
        """
        self.bit_config = bit_config
        self.quantizer = Quantizer()
        self.layer_configs = {}
        
    def quantize_model(self, model):
        """量化整个模型"""
        q_model = copy.deepcopy(model)
        q_model.quantized = True
        
        # 分析每层的激活值分布（模拟）
        for layer in q_model.layers:
            # 获取该层的位宽配置
            bits = self._get_layer_bits(layer.name)
            
            # 模拟激活值分布
            activations = self._simulate_activations(layer)
            
            # 计算量化参数
            scale, zero_point = self.quantizer.calculate_scale_zero_point(
                activations, bits
            )
            
            # 保存量化配置
            self.layer_configs[layer.name] = QuantizationConfig(
                bits=bits,
                scale=scale,
                zero_point=zero_point,
                signed=True
            )
            
            # 更新层的参数量（考虑量化）
            original_params = layer.params
            layer.params = int(original_params * bits / 32)  # 从FP32到指定位宽
        
        return q_model
    
    def _get_layer_bits(self, layer_name: str) -> int:
        """获取层的位宽配置"""
        # 匹配层名称
        for key in self.bit_config:
            if key in layer_name:
                return self.bit_config[key]
        
        # 默认8位
        return 8
    
    def _simulate_activations(self, layer) -> np.ndarray:
        """模拟层的激活值分布"""
        # 根据层类型生成不同的分布
        if layer.type == "Conv2D":
            # 卷积层通常有较集中的分布
            if "conv1" in layer.name:
                # 第一层分布较广
                return np.random.normal(0, 1.5, size=(1000,))
            else:
                # 后续层分布较窄
                return np.random.normal(0, 0.5, size=(1000,))
        elif layer.type == "FC":
            # 全连接层分布较广
            return np.random.normal(0, 2.0, size=(1000,))
        else:
            # 其他层
            return np.random.normal(0, 1.0, size=(1000,))
    
    def analyze_quantization_error(self, model) -> Dict:
        """分析量化误差"""
        errors = {}
        
        for layer in model.layers:
            if layer.name in self.layer_configs:
                config = self.layer_configs[layer.name]
                
                # 模拟原始值
                original = self._simulate_activations(layer)
                
                # 量化和反量化
                quantized = self.quantizer.quantize(original, config)
                dequantized = self.quantizer.dequantize(quantized, config)
                
                # 计算误差
                error = original - dequantized
                
                errors[layer.name] = {
                    'bits': config.bits,
                    'mse': np.mean(error ** 2),
                    'mae': np.mean(np.abs(error)),
                    'max_error': np.max(np.abs(error)),
                    'snr': self._calculate_snr(original, error)
                }
        
        return errors
    
    def _calculate_snr(self, signal: np.ndarray, noise: np.ndarray) -> float:
        """计算信噪比"""
        signal_power = np.mean(signal ** 2)
        noise_power = np.mean(noise ** 2)
        
        if noise_power == 0:
            return float('inf')
        
        snr = 10 * np.log10(signal_power / noise_power)
        return snr

class UniformQuantizer:
    """统一量化器"""
    
    def __init__(self, bits: int):
        self.bits = bits
        self.quantizer = Quantizer()
        
    def quantize_model(self, model):
        """使用统一位宽量化模型"""
        q_model = copy.deepcopy(model)
        q_model.quantized = True
        
        for layer in q_model.layers:
            # 模拟激活值
            activations = np.random.normal(0, 1.0, size=(1000,))
            
            # 计算量化参数
            scale, zero_point = self.quantizer.calculate_scale_zero_point(
                activations, self.bits
            )
            
            # 更新参数量
            original_params = layer.params
            layer.params = int(original_params * self.bits / 32)
        
        return q_model

class DynamicQuantizer:
    """动态量化器"""
    
    def __init__(self, target_compression_ratio: float):
        self.target_compression_ratio = target_compression_ratio
        self.quantizer = Quantizer()
        
    def quantize_model(self, model):
        """动态分配位宽以达到目标压缩比"""
        q_model = copy.deepcopy(model)
        q_model.quantized = True
        
        # 计算每层的敏感度（模拟）
        sensitivities = self._analyze_layer_sensitivity(model)
        
        # 根据敏感度分配位宽
        bit_allocation = self._allocate_bits(sensitivities, 
                                           self.target_compression_ratio)
        
        # 应用量化
        for layer in q_model.layers:
            bits = bit_allocation.get(layer.name, 8)
            
            # 更新参数量
            original_params = layer.params
            layer.params = int(original_params * bits / 32)
        
        return q_model
    
    def _analyze_layer_sensitivity(self, model) -> Dict[str, float]:
        """分析层的量化敏感度"""
        sensitivities = {}
        
        for layer in model.layers:
            # 简化的敏感度计算
            if layer.type == "Conv2D":
                if "conv1" in layer.name:
                    sensitivity = 0.9  # 第一层最敏感
                elif "conv2" in layer.name:
                    sensitivity = 0.7
                else:
                    sensitivity = 0.5
            elif layer.type == "FC":
                if "fc3" in layer.name or "fc" in layer.name and layer == model.layers[-1]:
                    sensitivity = 0.8  # 最后一层较敏感
                else:
                    sensitivity = 0.6
            else:
                sensitivity = 0.3
            
            sensitivities[layer.name] = sensitivity
        
        return sensitivities
    
    def _allocate_bits(self, sensitivities: Dict[str, float], 
                      target_ratio: float) -> Dict[str, int]:
        """根据敏感度分配位宽"""
        bit_allocation = {}
        
        # 可用的位宽选项
        bit_options = [4, 6, 8, 16]
        
        # 根据敏感度分配
        for layer_name, sensitivity in sensitivities.items():
            if sensitivity > 0.8:
                bits = 8
            elif sensitivity > 0.6:
                bits = 6
            else:
                bits = 4
            
            bit_allocation[layer_name] = bits
        
        return bit_allocation

class QuantizationAnalyzer:
    """量化分析器"""
    
    def __init__(self):
        self.results = {}
        
    def analyze_model_quantization(self, original_model, quantized_model) -> Dict:
        """分析模型量化效果"""
        analysis = {
            'compression_ratio': self._calculate_compression_ratio(
                original_model, quantized_model
            ),
            'layer_analysis': self._analyze_layers(
                original_model, quantized_model
            ),
            'overall_statistics': self._calculate_statistics(
                original_model, quantized_model
            )
        }
        
        return analysis
    
    def _calculate_compression_ratio(self, original, quantized) -> float:
        """计算压缩比"""
        original_size = original.get_model_size()
        quantized_size = quantized.get_model_size()
        return original_size / quantized_size
    
    def _analyze_layers(self, original, quantized) -> Dict:
        """分析每层的量化效果"""
        layer_analysis = {}
        
        for i, (orig_layer, quant_layer) in enumerate(
            zip(original.layers, quantized.layers)
        ):
            if orig_layer.params > 0:
                compression = orig_layer.params / quant_layer.params
                layer_analysis[orig_layer.name] = {
                    'original_params': orig_layer.params,
                    'quantized_params': quant_layer.params,
                    'compression_ratio': compression,
                    'type': orig_layer.type
                }
        
        return layer_analysis
    
    def _calculate_statistics(self, original, quantized) -> Dict:
        """计算整体统计信息"""
        orig_params = sum(l.params for l in original.layers)
        quant_params = sum(l.params for l in quantized.layers)
        
        return {
            'total_original_params': orig_params,
            'total_quantized_params': quant_params,
            'overall_compression': orig_params / quant_params if quant_params > 0 else 0,
            'model_size_mb': {
                'original': orig_params * 4 / 1e6,  # FP32
                'quantized': quant_params * 4 / 1e6  # 已经考虑了位宽
            }
        }
