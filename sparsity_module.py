"""
稀疏化处理模块
实现结构化稀疏和稀疏性分析
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import copy

class StructuredSparsity:
    """结构化稀疏处理"""
    
    def __init__(self, pattern: str = "2x2_block", target_sparsity: float = 0.5):
        """
        pattern: 稀疏模式，如 "2x2_block", "4x4_block", "channel", "filter"
        target_sparsity: 目标稀疏率
        """
        self.pattern = pattern
        self.target_sparsity = target_sparsity
        self.sparsity_mask = {}
        
    def apply_to_model(self, model):
        """应用稀疏化到模型"""
        sparse_model = copy.deepcopy(model)
        sparse_model.sparsity = self.target_sparsity
        
        for layer in sparse_model.layers:
            if layer.type == "Conv2D" or layer.type == "FC":
                # 生成稀疏掩码
                mask = self._generate_sparse_mask(layer)
                self.sparsity_mask[layer.name] = mask
                
                # 更新层的有效参数量
                sparsity_rate = self._calculate_actual_sparsity(mask)
                layer.params = int(layer.params * (1 - sparsity_rate))
                
                # 更新计算量（考虑零值跳过）
                layer.flops = int(layer.flops * (1 - sparsity_rate))
        
        return sparse_model
    
    def _generate_sparse_mask(self, layer) -> np.ndarray:
        """生成稀疏掩码"""
        if self.pattern == "2x2_block":
            return self._generate_block_sparse_mask(layer, block_size=2)
        elif self.pattern == "4x4_block":
            return self._generate_block_sparse_mask(layer, block_size=4)
        elif self.pattern == "channel":
            return self._generate_channel_sparse_mask(layer)
        elif self.pattern == "filter":
            return self._generate_filter_sparse_mask(layer)
        else:
            # 默认使用块稀疏
            return self._generate_block_sparse_mask(layer, block_size=2)
    
    def _generate_block_sparse_mask(self, layer, block_size: int) -> np.ndarray:
        """生成块稀疏掩码"""
        if layer.type == "Conv2D":
            # 卷积层：(out_channels, in_channels, kernel_h, kernel_w)
            out_ch = layer.out_channels
            in_ch = layer.in_channels
            k_size = layer.kernel_size
            
            # 创建掩码
            mask = np.ones((out_ch, in_ch, k_size, k_size))
            
            # 计算需要置零的块数
            total_blocks = (out_ch * in_ch * k_size * k_size) // (block_size ** 2)
            zero_blocks = int(total_blocks * self.target_sparsity)
            
            # 随机选择要置零的块
            block_indices = np.random.choice(total_blocks, zero_blocks, replace=False)
            
            # 应用块稀疏
            for idx in block_indices:
                # 计算块的位置
                block_per_filter = (in_ch * k_size * k_size) // (block_size ** 2)
                filter_idx = idx // block_per_filter
                
                if filter_idx < out_ch:
                    # 在该滤波器内随机选择一个块位置
                    i = np.random.randint(0, in_ch)
                    j = np.random.randint(0, k_size - block_size + 1)
                    k = np.random.randint(0, k_size - block_size + 1)
                    
                    # 置零该块
                    mask[filter_idx, i, j:j+block_size, k:k+block_size] = 0
            
        elif layer.type == "FC":
            # 全连接层：(out_features, in_features)
            out_f = layer.out_features
            in_f = layer.in_features
            
            mask = np.ones((out_f, in_f))
            
            # 计算块数
            blocks_per_row = in_f // block_size
            blocks_per_col = out_f // block_size
            total_blocks = blocks_per_row * blocks_per_col
            zero_blocks = int(total_blocks * self.target_sparsity)
            
            # 随机选择块
            for _ in range(zero_blocks):
                i = np.random.randint(0, blocks_per_col) * block_size
                j = np.random.randint(0, blocks_per_row) * block_size
                mask[i:i+block_size, j:j+block_size] = 0
        
        else:
            mask = np.ones((100, 100))  # 默认掩码
        
        return mask
    
    def _generate_channel_sparse_mask(self, layer) -> np.ndarray:
        """生成通道稀疏掩码"""
        if layer.type == "Conv2D":
            out_ch = layer.out_channels
            in_ch = layer.in_channels
            k_size = layer.kernel_size
            
            mask = np.ones((out_ch, in_ch, k_size, k_size))
            
            # 随机选择要裁剪的通道
            num_pruned = int(out_ch * self.target_sparsity)
            pruned_channels = np.random.choice(out_ch, num_pruned, replace=False)
            
            # 将选中的通道置零
            mask[pruned_channels, :, :, :] = 0
            
        elif layer.type == "FC":
            out_f = layer.out_features
            in_f = layer.in_features
            
            mask = np.ones((out_f, in_f))
            
            # 裁剪输出神经元
            num_pruned = int(out_f * self.target_sparsity)
            pruned_neurons = np.random.choice(out_f, num_pruned, replace=False)
            mask[pruned_neurons, :] = 0
        
        else:
            mask = np.ones((100, 100))
        
        return mask
    
    def _generate_filter_sparse_mask(self, layer) -> np.ndarray:
        """生成滤波器稀疏掩码"""
        if layer.type == "Conv2D":
            out_ch = layer.out_channels
            in_ch = layer.in_channels
            k_size = layer.kernel_size
            
            mask = np.ones((out_ch, in_ch, k_size, k_size))
            
            # 计算每个滤波器的重要性（模拟）
            importance = np.random.rand(out_ch, in_ch)
            
            # 根据重要性排序并裁剪
            threshold = np.percentile(importance, self.target_sparsity * 100)
            
            for i in range(out_ch):
                for j in range(in_ch):
                    if importance[i, j] < threshold:
                        mask[i, j, :, :] = 0
        
        elif layer.type == "FC":
            # 对于全连接层，使用行稀疏
            return self._generate_channel_sparse_mask(layer)
        
        else:
            mask = np.ones((100, 100))
        
        return mask
    
    def _calculate_actual_sparsity(self, mask: np.ndarray) -> float:
        """计算实际稀疏率"""
        total_elements = mask.size
        zero_elements = np.sum(mask == 0)
        return zero_elements / total_elements

class SparsityAnalyzer:
    """稀疏性分析器"""
    
    def analyze_model(self, model) -> Dict:
        """分析模型的稀疏性"""
        analysis = {
            'overall_sparsity': model.sparsity if hasattr(model, 'sparsity') else 0.0,
            'layer_sparsity': {},
            'computation_savings': {},
            'memory_savings': {},
            'skip_ratio': 0.0
        }
        
        total_original_flops = 0
        total_sparse_flops = 0
        total_original_params = 0
        total_sparse_params = 0
        
        for layer in model.layers:
            if layer.type in ["Conv2D", "FC"]:
                # 获取原始参数量和计算量
                original_params = self._get_original_params(layer)
                original_flops = self._get_original_flops(layer)
                
                # 当前（稀疏后）的参数量和计算量
                sparse_params = layer.params
                sparse_flops = layer.flops
                
                # 计算节省比例
                param_savings = 1 - (sparse_params / original_params) if original_params > 0 else 0
                flop_savings = 1 - (sparse_flops / original_flops) if original_flops > 0 else 0
                
                analysis['layer_sparsity'][layer.name] = {
                    'sparsity_rate': param_savings,
                    'computation_savings': flop_savings,
                    'memory_savings': param_savings
                }
                
                total_original_flops += original_flops
                total_sparse_flops += sparse_flops
                total_original_params += original_params
                total_sparse_params += sparse_params
        
        # 计算整体指标
        analysis['skip_ratio'] = 1 - (total_sparse_flops / total_original_flops) if total_original_flops > 0 else 0
        analysis['computation_savings']['total'] = analysis['skip_ratio']
        analysis['memory_savings']['total'] = 1 - (total_sparse_params / total_original_params) if total_original_params > 0 else 0
        
        return analysis
    
    def _get_original_params(self, layer) -> int:
        """获取层的原始参数量"""
        if layer.type == "Conv2D":
            return layer.out_channels * (layer.in_channels * layer.kernel_size ** 2 + 1)
        elif layer.type == "FC":
            return layer.out_features * (layer.in_features + 1)
        return 0
    
    def _get_original_flops(self, layer) -> int:
        """获取层的原始计算量"""
        if layer.type == "Conv2D":
            output_size = layer.output_shape[1] * layer.output_shape[2]
            return 2 * self._get_original_params(layer) * output_size
        elif layer.type == "FC":
            return 2 * self._get_original_params(layer)
        return 0
    
    def analyze_sparsity_pattern(self, sparsity_mask: Dict[str, np.ndarray]) -> Dict:
        """分析稀疏模式的特性"""
        pattern_analysis = {}
        
        for layer_name, mask in sparsity_mask.items():
            # 分析连续零值的分布
            if mask.ndim == 4:  # 卷积层
                # 分析块稀疏的规则性
                regularity = self._analyze_block_regularity(mask)
            elif mask.ndim == 2:  # 全连接层
                regularity = self._analyze_row_regularity(mask)
            else:
                regularity = 0.0
            
            pattern_analysis[layer_name] = {
                'regularity': regularity,
                'hardware_efficiency': self._estimate_hardware_efficiency(mask),
                'memory_access_pattern': self._analyze_memory_pattern(mask)
            }
        
        return pattern_analysis
    
    def _analyze_block_regularity(self, mask: np.ndarray, block_size: int = 2) -> float:
        """分析块稀疏的规则性"""
        # 检查2x2块的规则性
        regular_blocks = 0
        total_blocks = 0
        
        if mask.ndim == 4:
            out_ch, in_ch, h, w = mask.shape
            for i in range(0, h - block_size + 1, block_size):
                for j in range(0, w - block_size + 1, block_size):
                    for oc in range(out_ch):
                        for ic in range(in_ch):
                            block = mask[oc, ic, i:i+block_size, j:j+block_size]
                            total_blocks += 1
                            
                            # 检查是否为全零或全一块
                            if np.all(block == 0) or np.all(block == 1):
                                regular_blocks += 1
        
        return regular_blocks / total_blocks if total_blocks > 0 else 0
    
    def _analyze_row_regularity(self, mask: np.ndarray) -> float:
        """分析行稀疏的规则性"""
        if mask.ndim == 2:
            rows, cols = mask.shape
            regular_rows = 0
            
            for i in range(rows):
                # 检查整行是否全零或全一
                if np.all(mask[i] == 0) or np.all(mask[i] == 1):
                    regular_rows += 1
            
            return regular_rows / rows
        
        return 0.0
    
    def _estimate_hardware_efficiency(self, mask: np.ndarray) -> float:
        """估计硬件实现效率"""
        # 基于稀疏模式的规则性估算硬件效率
        sparsity = np.sum(mask == 0) / mask.size
        
        # 规则的稀疏模式有更高的硬件效率
        if mask.ndim == 4:
            regularity = self._analyze_block_regularity(mask)
        else:
            regularity = self._analyze_row_regularity(mask)
        
        # 硬件效率 = 基础效率 + 规则性加成
        base_efficiency = 1 - sparsity * 0.5  # 稀疏性降低效率
        regularity_bonus = regularity * 0.3    # 规则性提升效率
        
        return min(base_efficiency + regularity_bonus, 1.0)
    
    def _analyze_memory_pattern(self, mask: np.ndarray) -> str:
        """分析内存访问模式"""
        sparsity = np.sum(mask == 0) / mask.size
        
        if mask.ndim == 4:
            regularity = self._analyze_block_regularity(mask)
        else:
            regularity = self._analyze_row_regularity(mask)
        
        if regularity > 0.8:
            return "Regular - Hardware Friendly"
        elif regularity > 0.5:
            return "Semi-Regular - Moderate Efficiency"
        else:
            return "Irregular - Low Efficiency"
