"""
CNN模型定义模块
包含LeNet-5, AlexNet, VGG-16, MobileNet-V2, ResNet-50等模型的简化实现
"""

import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass

@dataclass
class Layer:
    """网络层基类"""
    name: str
    type: str
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    params: int = 0
    flops: int = 0
    
class ConvLayer(Layer):
    """卷积层"""
    def __init__(self, name: str, in_channels: int, out_channels: int, 
                 kernel_size: int, stride: int, padding: int,
                 input_height: int, input_width: int):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # 计算输出尺寸
        output_height = (input_height + 2 * padding - kernel_size) // stride + 1
        output_width = (input_width + 2 * padding - kernel_size) // stride + 1
        
        # 计算参数量和FLOPs
        params = out_channels * (in_channels * kernel_size * kernel_size + 1)
        flops = 2 * params * output_height * output_width
        
        super().__init__(
            name=name,
            type="Conv2D",
            input_shape=(in_channels, input_height, input_width),
            output_shape=(out_channels, output_height, output_width),
            params=params,
            flops=flops
        )

class FCLayer(Layer):
    """全连接层"""
    def __init__(self, name: str, in_features: int, out_features: int):
        self.in_features = in_features
        self.out_features = out_features
        
        params = out_features * (in_features + 1)
        flops = 2 * params
        
        super().__init__(
            name=name,
            type="FC",
            input_shape=(in_features,),
            output_shape=(out_features,),
            params=params,
            flops=flops
        )

class PoolingLayer(Layer):
    """池化层"""
    def __init__(self, name: str, channels: int, input_height: int, 
                 input_width: int, pool_size: int, stride: int):
        output_height = (input_height - pool_size) // stride + 1
        output_width = (input_width - pool_size) // stride + 1
        
        super().__init__(
            name=name,
            type="Pooling",
            input_shape=(channels, input_height, input_width),
            output_shape=(channels, output_height, output_width),
            params=0,
            flops=channels * output_height * output_width * pool_size * pool_size
        )

class CNNModel:
    """CNN模型基类"""
    def __init__(self, name: str):
        self.name = name
        self.layers: List[Layer] = []
        self.quantized = False
        self.sparsity = 0.0
        
    def add_layer(self, layer: Layer):
        """添加层"""
        self.layers.append(layer)
        
    def get_model_size(self) -> int:
        """获取模型大小（字节）"""
        total_params = sum(layer.params for layer in self.layers)
        if self.quantized:
            # 假设平均6位量化
            return total_params * 6 // 8
        else:
            return total_params * 4  # FP32
            
    def get_gops(self) -> float:
        """获取总计算量（GOPs）"""
        total_flops = sum(layer.flops for layer in self.layers)
        return total_flops / 1e9
        
    def get_compression_ratio(self) -> float:
        """获取压缩比"""
        if self.quantized:
            return 32 / 6  # FP32到6位平均
        return 1.0
        
    def get_layer_info(self) -> Dict:
        """获取层信息"""
        info = {
            'total_layers': len(self.layers),
            'conv_layers': sum(1 for l in self.layers if l.type == "Conv2D"),
            'fc_layers': sum(1 for l in self.layers if l.type == "FC"),
            'total_params': sum(l.params for l in self.layers),
            'total_flops': sum(l.flops for l in self.layers)
        }
        return info

class LeNet5(CNNModel):
    """LeNet-5模型"""
    def __init__(self):
        super().__init__("LeNet-5")
        
        # 输入: 28x28x1
        self.add_layer(ConvLayer("conv1", 1, 6, 5, 1, 0, 28, 28))  # -> 24x24x6
        self.add_layer(PoolingLayer("pool1", 6, 24, 24, 2, 2))     # -> 12x12x6
        self.add_layer(ConvLayer("conv2", 6, 16, 5, 1, 0, 12, 12)) # -> 8x8x16
        self.add_layer(PoolingLayer("pool2", 16, 8, 8, 2, 2))      # -> 4x4x16
        self.add_layer(FCLayer("fc1", 16*4*4, 120))
        self.add_layer(FCLayer("fc2", 120, 84))
        self.add_layer(FCLayer("fc3", 84, 10))

class AlexNet(CNNModel):
    """AlexNet模型（简化版）"""
    def __init__(self):
        super().__init__("AlexNet")
        
        # 输入: 224x224x3
        self.add_layer(ConvLayer("conv1", 3, 96, 11, 4, 2, 224, 224))   # -> 55x55x96
        self.add_layer(PoolingLayer("pool1", 96, 55, 55, 3, 2))         # -> 27x27x96
        self.add_layer(ConvLayer("conv2", 96, 256, 5, 1, 2, 27, 27))    # -> 27x27x256
        self.add_layer(PoolingLayer("pool2", 256, 27, 27, 3, 2))        # -> 13x13x256
        self.add_layer(ConvLayer("conv3", 256, 384, 3, 1, 1, 13, 13))   # -> 13x13x384
        self.add_layer(ConvLayer("conv4", 384, 384, 3, 1, 1, 13, 13))   # -> 13x13x384
        self.add_layer(ConvLayer("conv5", 384, 256, 3, 1, 1, 13, 13))   # -> 13x13x256
        self.add_layer(PoolingLayer("pool3", 256, 13, 13, 3, 2))        # -> 6x6x256
        self.add_layer(FCLayer("fc1", 256*6*6, 4096))
        self.add_layer(FCLayer("fc2", 4096, 4096))
        self.add_layer(FCLayer("fc3", 4096, 1000))

class VGG16(CNNModel):
    """VGG-16模型"""
    def __init__(self):
        super().__init__("VGG-16")
        
        # 输入: 224x224x3
        # Block 1
        self.add_layer(ConvLayer("conv1_1", 3, 64, 3, 1, 1, 224, 224))
        self.add_layer(ConvLayer("conv1_2", 64, 64, 3, 1, 1, 224, 224))
        self.add_layer(PoolingLayer("pool1", 64, 224, 224, 2, 2))
        
        # Block 2
        self.add_layer(ConvLayer("conv2_1", 64, 128, 3, 1, 1, 112, 112))
        self.add_layer(ConvLayer("conv2_2", 128, 128, 3, 1, 1, 112, 112))
        self.add_layer(PoolingLayer("pool2", 128, 112, 112, 2, 2))
        
        # Block 3
        self.add_layer(ConvLayer("conv3_1", 128, 256, 3, 1, 1, 56, 56))
        self.add_layer(ConvLayer("conv3_2", 256, 256, 3, 1, 1, 56, 56))
        self.add_layer(ConvLayer("conv3_3", 256, 256, 3, 1, 1, 56, 56))
        self.add_layer(PoolingLayer("pool3", 256, 56, 56, 2, 2))
        
        # Block 4
        self.add_layer(ConvLayer("conv4_1", 256, 512, 3, 1, 1, 28, 28))
        self.add_layer(ConvLayer("conv4_2", 512, 512, 3, 1, 1, 28, 28))
        self.add_layer(ConvLayer("conv4_3", 512, 512, 3, 1, 1, 28, 28))
        self.add_layer(PoolingLayer("pool4", 512, 28, 28, 2, 2))
        
        # Block 5
        self.add_layer(ConvLayer("conv5_1", 512, 512, 3, 1, 1, 14, 14))
        self.add_layer(ConvLayer("conv5_2", 512, 512, 3, 1, 1, 14, 14))
        self.add_layer(ConvLayer("conv5_3", 512, 512, 3, 1, 1, 14, 14))
        self.add_layer(PoolingLayer("pool5", 512, 14, 14, 2, 2))
        
        # FC layers
        self.add_layer(FCLayer("fc1", 512*7*7, 4096))
        self.add_layer(FCLayer("fc2", 4096, 4096))
        self.add_layer(FCLayer("fc3", 4096, 1000))

class MobileNetV2(CNNModel):
    """MobileNet-V2模型（简化版）"""
    def __init__(self):
        super().__init__("MobileNet-V2")
        
        # 简化的MobileNetV2结构
        # 输入: 224x224x3
        self.add_layer(ConvLayer("conv1", 3, 32, 3, 2, 1, 224, 224))    # -> 112x112x32
        
        # Inverted residual blocks (简化表示)
        self.add_layer(ConvLayer("block1", 32, 16, 3, 1, 1, 112, 112))
        self.add_layer(ConvLayer("block2", 16, 24, 3, 2, 1, 112, 112))  # -> 56x56x24
        self.add_layer(ConvLayer("block3", 24, 32, 3, 2, 1, 56, 56))    # -> 28x28x32
        self.add_layer(ConvLayer("block4", 32, 64, 3, 2, 1, 28, 28))    # -> 14x14x64
        self.add_layer(ConvLayer("block5", 64, 96, 3, 1, 1, 14, 14))
        self.add_layer(ConvLayer("block6", 96, 160, 3, 2, 1, 14, 14))   # -> 7x7x160
        self.add_layer(ConvLayer("block7", 160, 320, 3, 1, 1, 7, 7))
        
        # Final layers
        self.add_layer(ConvLayer("conv_last", 320, 1280, 1, 1, 0, 7, 7))
        self.add_layer(PoolingLayer("pool", 1280, 7, 7, 7, 1))
        self.add_layer(FCLayer("fc", 1280, 1000))

class ResNet50(CNNModel):
    """ResNet-50模型（简化版）"""
    def __init__(self):
        super().__init__("ResNet-50")
        
        # 输入: 224x224x3
        self.add_layer(ConvLayer("conv1", 3, 64, 7, 2, 3, 224, 224))    # -> 112x112x64
        self.add_layer(PoolingLayer("pool1", 64, 112, 112, 3, 2))       # -> 56x56x64
        
        # Residual blocks (简化表示)
        # Stage 2
        self._add_residual_block("res2a", 64, 256, 56, downsample=False)
        self._add_residual_block("res2b", 256, 256, 56, downsample=False)
        self._add_residual_block("res2c", 256, 256, 56, downsample=False)
        
        # Stage 3
        self._add_residual_block("res3a", 256, 512, 56, downsample=True)
        self._add_residual_block("res3b", 512, 512, 28, downsample=False)
        self._add_residual_block("res3c", 512, 512, 28, downsample=False)
        self._add_residual_block("res3d", 512, 512, 28, downsample=False)
        
        # Stage 4
        self._add_residual_block("res4a", 512, 1024, 28, downsample=True)
        self._add_residual_block("res4b", 1024, 1024, 14, downsample=False)
        self._add_residual_block("res4c", 1024, 1024, 14, downsample=False)
        self._add_residual_block("res4d", 1024, 1024, 14, downsample=False)
        self._add_residual_block("res4e", 1024, 1024, 14, downsample=False)
        self._add_residual_block("res4f", 1024, 1024, 14, downsample=False)
        
        # Stage 5
        self._add_residual_block("res5a", 1024, 2048, 14, downsample=True)
        self._add_residual_block("res5b", 2048, 2048, 7, downsample=False)
        self._add_residual_block("res5c", 2048, 2048, 7, downsample=False)
        
        # Final layers
        self.add_layer(PoolingLayer("avg_pool", 2048, 7, 7, 7, 1))
        self.add_layer(FCLayer("fc", 2048, 1000))
        
    def _add_residual_block(self, name: str, in_channels: int, out_channels: int,
                           size: int, downsample: bool):
        """添加残差块（简化版）"""
        stride = 2 if downsample else 1
        
        # 1x1 conv
        self.add_layer(ConvLayer(f"{name}_1x1_reduce", in_channels, 
                                out_channels//4, 1, stride, 0, size, size))
        
        # 3x3 conv
        new_size = size // 2 if downsample else size
        self.add_layer(ConvLayer(f"{name}_3x3", out_channels//4, 
                                out_channels//4, 3, 1, 1, new_size, new_size))
        
        # 1x1 conv expand
        self.add_layer(ConvLayer(f"{name}_1x1_expand", out_channels//4, 
                                out_channels, 1, 1, 0, new_size, new_size))
