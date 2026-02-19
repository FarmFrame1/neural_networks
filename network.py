import math
import random
import time
if False:
	from warnings import deprecated
from io import BufferedWriter, BufferedReader
from math import sqrt
from typing import Iterable, overload, Optional, Union, Callable, List, Generator, Any, Dict, Type, Tuple

import msgpack
import numpy as np

try:
	import core
except ModuleNotFoundError:
	from . import core
import abc
from abc import abstractmethod

from core import Matrix, ColVector, RowVector, DEBUG, rangelen, ConvolutionImage, Tensor, EqIf, ConvolutionImage_, \
	ConvolutionImageMatrix, ConvolutionImageColVector, rand_nk_to_k, descartes_product

exec('deprecated = lambda x: x')


class Layer(metaclass=abc.ABCMeta):
	'''
	层
	'''

	@abstractmethod
	def __init__(self, *args, **kwargs):
		self.inputs: Optional[Union[Matrix, RowVector, ColVector, List[ConvolutionImage]], Tensor] = None
		self.outputs: Optional[Union[Matrix, RowVector, ColVector, List[ConvolutionImage]], Tensor] = None

	@abstractmethod
	def forward(self, inputs: Tensor): ...

	@abstractmethod
	def backward(self, deltas: Tensor, learning_rate: float): ...

	@abstractmethod
	def to_value(self): ...

	@classmethod
	@abstractmethod
	def from_value(cls, value): return cls()

	@abstractmethod
	def input_size(self) -> Union[Tuple[Union[int, EqIf], ...], EqIf]: ...

	@abstractmethod
	def output_size(self) -> Union[Tuple[Union[int, EqIf], ...], EqIf]: ...


class NeuralNetworks(Layer):
	'''
	神经网络模型
	'''

	def __init__(self, layers: Iterable[Layer] = ()):
		self.layers = list(layers)

	def add_layer(self, layer: Layer):
		self.layers.append(layer)

	def predict(self, inputs):
		for layer in self.layers:
			layer.inputs = inputs
			inputs = layer.forward(inputs)
			layer.outputs = inputs
		return inputs

	if False:
		def forward(self, inputs) -> Tensor: ...
	exec('forward = predict')

	def train(self, deltas, learning_rate: float):
		# ret = self.loss(deltas)
		for layer in reversed(self.layers):
			deltas = layer.backward(deltas, learning_rate)
			# print(f'{deltas=}')
			layer.inputs = None
			layer.outputs = None
		return deltas

	if False:
		def backward(self, deltas, learning_rate: float) -> Tensor: ...
	exec('backward = train')

	def to_value(self):
		return [layer.to_value() for layer in self.layers]

	@classmethod
	def from_value(cls, value):
		return cls(
			[
				ConnectLayer.from_value(layer) for layer in value
			]
		)

	def save(self, file: BufferedWriter):
		msgpack.dump(self.to_value(), file)

	@classmethod
	def load(cls, file: BufferedReader):
		return cls.from_value(msgpack.load(file))

	def input_size(self) -> Tuple[int, ...]:
		return self.layers[0].input_size()

	def output_size(self) -> Tuple[int, ...]:
		return self.layers[-1].output_size()

	def check(self):
		last_layer = None
		for layer in self.layers:
			if last_layer is not None:
				if last_layer.output_size() != layer.input_size():
					raise ValueError(f'上一层的输出大小{last_layer.output_size()}不是下一层的输入大小{layer.input_size()}。')
			last_layer = layer


class Activation:
	def __init__(self, func: Callable[[float], float], func_derivative: Callable[[float], float]):
		self.func = func
		self.derivative = func_derivative

	@property
	def name(self):
		for item in Activation.__dict__:
			if Activation.__dict__[item] is self:
				return item
		raise NameError

	def __call__(self, x: float):
		return self.func(x)

	NONE: "Activation"
	RELU: "Activation"
	SIGMOID: "Activation"
	ACTIVATION1: "Activation"
	ACTIVATION2: "Activation"
	ACTIVATION3: "Activation"
	ACTIVATION3_0TO1: "Activation"
	ACTIVATION4: "Activation"
	ACTIVATION5_POINT5: "Activation"
	ASINH: "Activation"
	LEAKY_RELU_POINT5: "Activation"


Activation.NONE = Activation(lambda x: x, lambda x: 1.)
Activation.RELU = Activation(core.relu, core.relu_derivative)
Activation.SIGMOID = Activation(core.sigmoid, core.sigmoid_derivative)
Activation.ASINH = Activation(core.asinh, core.asinh_derivative)
Activation.LEAKY_RELU_POINT5 = Activation(core.leaky_relu(.5), core.leaky_relu_derivative(.5))
Activation.ACTIVATION1 = Activation(core.activation_1, core.activation_1_derivative)
Activation.ACTIVATION2 = Activation(core.activation_2, core.activation_2_derivative)
Activation.ACTIVATION3 = Activation(core.activation_3, core.activation_3_derivative)
Activation.ACTIVATION3_0TO1 = Activation(
	lambda x: (core.activation_3(x * 2) + 1) * .5,
	lambda x: (core.activation_3_derivative(x * 2) + 1) * .5
)
Activation.ACTIVATION4 = Activation(core.activation_4, core.activation_4_derivative)
Activation.ACTIVATION5_POINT5 = Activation(core.activation_5(.5), core.activation_5_derivative(.5))


class ConnectLayer(Layer):
	'''
	全连接层
	'''

	@overload
	def __init__(self, width, height, /): ...
	@overload
	def __init__(self, weights: Matrix, biases: ColVector): ...

	def __init__(self, weights, biases):
		if isinstance(weights, int) and isinstance(biases, int):
			weights, biases = (
				Matrix.new_all(weights, biases, core.rand_nk_to_k(1 / weights)),
				ColVector.new_all(weights, core.rand_nk_to_k(1 / weights)),
			)
		self.weights: Matrix = weights
		self.biases: ColVector = biases

	def forward(self, inputs: ColVector):
		return self.weights * inputs + self.biases

	def backward(self, deltas: ColVector, learning_rate: float):
		if self.inputs is None:
			raise ValueError('必须先调用forward才能调用backward。')
		self.weights += deltas * self.inputs.to_row() * learning_rate
		self.biases += deltas * learning_rate
		return self.weights.T * deltas

	def to_value(self):
		return (
			self.weights.value.tolist(),
			self.biases.value.tolist(),
		)

	@classmethod
	def from_value(cls, value):
		return cls(
			Matrix(value[0]),
			ColVector(value[1]),
		)

	def input_size(self) -> Tuple[int, ...]:
		return self.weights.width,

	def output_size(self) -> Tuple[int, ...]:
		return self.weights.height,


class ActivationLayer(Layer):
	def __init__(self, activation: Activation):
		self.activation = activation

	def forward(self, inputs: Tensor):
		if isinstance(inputs, list):
			return [self.forward(input_) for input_ in inputs]
		return type(inputs)(Tensor(Tensor.map(self.activation, inputs.value)))

	def backward(self, deltas, learning_rate: float):
		if isinstance(deltas, list):
			ret = []
			old_inputs = self.inputs
			for i, delta in enumerate(deltas):
				self.inputs = old_inputs[i]
				ret.append(self.backward(delta, learning_rate))
			self.inputs = old_inputs
			return ret
		return type(deltas)(
			Tensor(
				Tensor.map(
					lambda delta, z: delta * self.activation.derivative(z),
					deltas.value, self.inputs.value
				)
			)
		)

	def to_value(self):
		return (self.activation.name,)

	@classmethod
	def from_value(cls, value):
		return getattr(Activation, value)

	def input_size(self) -> EqIf:
		return EqIf.ALL_EQ

	def output_size(self) -> EqIf:
		return EqIf.ALL_EQ


@deprecated
class UnfoldLayer(Layer):
	'''
	展开
	Never Gonna Give You Up
	'''

	def __init__(self, height: int, width: int, depth: int):
		self.width = width
		self.height = height
		self.depth = depth

	def forward(self, inputs: List[ConvolutionImage]) -> ColVector:
		ret = []
		for matrix in inputs:
			for row in matrix.value:
				ret.extend(row)
		if DEBUG:
			if len(ret) != self.width * self.height * len(inputs):
				raise \
					ValueError(
						f'展开层展开前的大小不对, 是{len(ret)}, 不是{self.width * self.height}'
					)
		return ColVector(ret)

	def backward(self, deltas: ColVector, learning_rate: float) -> List[ConvolutionImage]:
		deltas = list(deltas)
		ret: List[ConvolutionImage] = []
		for outer_i in range(self.depth):
			offset = outer_i * self.height * self.width
			append = []
			for i in range(self.height):
				append.append(deltas[offset + self.width * i: offset + self.width * (i + 1)])
			if DEBUG:
				if len(append) != self.height:
					raise \
						ValueError(
							f'展开层展开后的大小不对, 是{len(deltas)}, 不是{self.width * self.height}'
						)
			ret.append(ConvolutionImage(append))
		return ret

	def to_value(self):
		return self.width, self.height, self.depth

	@classmethod
	def from_value(cls, value):
		return cls(value[0], value[1], value[2])

	def input_size(self) -> Tuple[int, ...]:
		return self.depth, self.height, self.width

	def output_size(self) -> Tuple[int, ...]:
		return self.depth * self.width * self.height,


@deprecated
class ConvolutionalLayer(Layer):
	'''
	卷积层
	'''

	@overload
	def __init__(
			self,
			height: int, width: int,
			depth: int, count: int,
			pad_height,
			pad_width,
			input_height,
			input_width,
			/,
	): ...
	@overload
	def __init__(
			self,
			weights: List[List[ConvolutionImage]],
			biases: List[ConvolutionImage],
			pad_height,
			pad_width,
	): ...

	def __init__(
			self,
			weights,
			biases,
			pad_height,
			pad_width,
			*others
	):
		if not others:
			self.weights: List[List[ConvolutionImage]] = weights
			self.biases: List[ConvolutionImage] = biases
			self.pad_height: int = pad_height
			self.pad_width: int = pad_width
		else:
			height, width, depth, count, (pad_height, pad_width, input_height, input_width) = \
				weights, biases, pad_height, pad_width, others
			self.weights = []
			for kernel in range(count):
				append = []
				for layer in range(depth):
					append.append(
						ConvolutionImage.new_all(height, width, core.rand_nk_to_k(1 / (width * height * count)))
					)
					# 不行, 会炸。
					# append[-1] /= 2
					# append[-1].value[height // 2][width // 2] = 1 / sqrt(width * height)
				self.weights.append(append)
			self.biases = []
			for kernel in range(count):
				self.biases.append(
					ConvolutionImage.new_all(
						*ConvolutionImage.convolve_size(input_height, input_width, height, width, pad_height, pad_width),
						core.rand_nk_to_k(1 / (input_width * input_height))
					)
				)
			self.pad_width = pad_width
			self.pad_height = pad_height

	def forward(self, inputs: List[ConvolutionImage]) -> List[ConvolutionImage]:
		ret = []
		if DEBUG and len(self.weights) != len(self.biases):
			raise \
				ValueError
		for weights, biases in zip(self.weights, self.biases):
			outputs = ConvolutionImage.zero(ConvolutionImage.convolve_size(*inputs[0].size, *weights[0].size, self.pad_height, self.pad_width))
			if DEBUG and len(inputs) != len(weights):
				raise \
					ValueError(f'输入的长度为{len(inputs)}, 卷积核的厚度为{len(weights)}, 不一样。')
			for inputs_, kernel in zip(inputs, weights):
				outputs += inputs_.pad(self.pad_height, self.pad_width).convolve(kernel)
			outputs += biases
			# for row in rangelen(outputs):
			# 	for col in rangelen(outputs[row]):
			# 		outputs[row][col] = self.activation(outputs[row][col])
			ret.append(outputs)
		return ret

	def backward(self, deltas: List[ConvolutionImage], learning_rate: float) -> List[ConvolutionImage]:
		ret = []
		for i, delta in enumerate(deltas):
			self.biases[i] += delta * learning_rate
		for layer in rangelen(self.weights[0]):
			append = ConvolutionImage(np.zeros(self.inputs[0].size))
			for i, weights in enumerate(self.weights):
				append += (
					deltas[i]
					.pad(weights[0].height - 1, weights[0].width - 1)
					.convolve(weights[layer].turn_π())
					.unpad(self.pad_height, self.pad_width)
				)
				weights[layer] += (
					self.inputs[layer]
					.pad(self.pad_height, self.pad_width)
					.convolve(deltas[i])
				) * learning_rate
			ret.append(append)
		return ret

	def to_value(self):
		return (
			[[weight.value.tolist() for weight in weights] for weights in self.weights],
			[bias.value.tolist() for bias in self.biases],
			self.pad_height,
			self.pad_width,
		)

	@classmethod
	def from_value(cls, value):
		return cls(
			value[0],
			value[1],
			value[2],
			value[3],
		)

	def input_size(self) -> Tuple[int, ...]:
		return (
			len(self.weights[0]),
			self.biases[0].height - 1 + self.weights[0][0].height - (self.pad_height << 1),
			self.biases[0].width - 1 + self.weights[0][0].width - (self.pad_width << 1),
		)

	def output_size(self) -> Tuple[int, ...]:
		return len(self.weights), self.biases[0].height, self.biases[0].width


class PadLayer(Layer):
	'''
	扩展层
	'''

	def __init__(self, inputs_size: Tuple[int, ...], pad_width: int):
		self.inputs_size = inputs_size
		self.pad_width = pad_width

	def forward(self, inputs: ConvolutionImageColVector):
		outputs = inputs.to_np_matrix()
		for i in range(inputs.height):
			for j in range(inputs.width):
				outputs[i][j] = outputs[i][j].pad(self.pad_width)
		return ConvolutionImageColVector.from_np_matrix(outputs)

	def backward(self, deltas: ConvolutionImageColVector, learning_rate: float):
		outputs = deltas.to_np_matrix()
		for i in range(deltas.height):
			for j in range(deltas.width):
				outputs[i][j] = outputs[i][j].unpad(self.pad_width)
		return ConvolutionImageColVector.from_np_matrix(outputs)

	def to_value(self):
		raise NotImplementedError

	@classmethod
	def from_value(cls, value):
		raise NotImplementedError

	def input_size(self) -> Union[Tuple[Union[int, EqIf], ...], EqIf]:
		return self.inputs_size

	def output_size(self) -> Union[Tuple[Union[int, EqIf], ...], EqIf]:
		return tuple(np.array(self.inputs_size) - self.pad_width)


class ConvolutionalLayer_(Layer):
	'''
	卷积层
	'''

	@overload
	def __init__(self, input_size: Tuple[int, ...], conv_size: Tuple[int, ...], /, mat_height: int, mat_width: int): ...
	@overload
	def __init__(self, weights: ConvolutionImageMatrix, biases: ConvolutionImageColVector): ...

	def __init__(self, weights, biases, mat_height=None, mat_width=None):
		if mat_height is not None and mat_width is not None:
			input_size: Tuple[int, ...] = weights
			conv_size: Tuple[int, ...] = biases
			weights = ConvolutionImageMatrix(
				Tensor.new_all((mat_height, mat_width) + conv_size, rand_nk_to_k(1 / (mat_width * math.prod(conv_size))))
			)
			biases = ConvolutionImageColVector(
				Tensor.new_all((mat_height, 1) + tuple(ConvolutionImage_.inner_convolve_size(conv_size, input_size)), rand_nk_to_k(1 / (mat_width * math.prod(input_size))))
			)
		self.weights = weights
		self.biases = biases

	def forward(self, inputs: ConvolutionImageColVector) -> ConvolutionImageColVector:
		return self.weights.inner * inputs + self.biases

	def backward(self, deltas: ConvolutionImageColVector, learning_rate: float) -> ConvolutionImageColVector:
		self.biases += deltas * learning_rate
		self.weights += deltas.inner * self.inputs.to_row() * learning_rate
		ret = self.weights.T.outer * deltas
		return ret

	def to_value(self):
		raise NotImplementedError

	@classmethod
	def from_value(cls, value):
		raise NotImplementedError

	def input_size(self) -> Union[Tuple[Union[int, EqIf], ...], EqIf]:
		return (self.weights.width, 1) + ConvolutionImage_.convolve_size(self.weights.size[2:], self.biases.size[2:])

	def output_size(self) -> Union[Tuple[Union[int, EqIf], ...], EqIf]:
		return self.biases.size


@deprecated
class PoolingLayer(Layer):
	'''
	池化层
	'''

	def __init__(self, old_height: int, old_width: int, scale: int, old_depth: int):
		if DEBUG:
			if old_width % scale:
				raise ValueError(f'池化层旧的宽度{old_width}不是缩放{scale}倍数')
			if old_height % scale:
				raise ValueError(f'池化层旧的高度{old_height}不是缩放{scale}倍数')
		self.old_width = old_width
		self.old_height = old_height
		self.old_depth = old_depth
		self.scale = scale
		self.maxs: List[List[List[Optional[List[float]]]]] = [
			[[None] * (old_width // scale) for _ in range(old_height // scale)]
			for _ in range(old_depth)
		]

	def pooling_func(self, x: Iterable[float], i: int, j: int, k: int):
		...
		'''self.maxs[i][j][k] = [val * val for val in x]
		return sum(val * val * val for val in x) / sum(self.maxs[i][j][k])'''
		max_ = -float('inf')
		max_i = -1
		for ind, val in enumerate(x):
			if val > max_:
				max_ = val
				max_i = i
		self.maxs[i][j][k] = [float(int(ind == max_i)) for ind in rangelen(x)]
		return max_

	def pooling_func_derivative(self, x: float, i: int, j: int, k: int):
		...
		'''x_div_sum_squares = x / sum(self.maxs[i][j][k])
		ret = [val * x_div_sum_squares for val in self.maxs[i][j][k]]
		self.maxs[i][j][k] = None
		return ret'''
		ret = [i * x for i in self.maxs[i][j][k]]
		self.maxs[i][j][k] = None
		return ret

	@staticmethod
	def unfold(matrix: Iterable[Iterable[float]], row: int, col: int, height: int, width: int) -> Generator[float, Any, None]:
		'''
		展开分块矩阵的其中一块
		:param matrix: 矩阵
		:param row: 的第 行
		:param col: 的第 列
		:param height: 高
		:param width: 宽
		:return: 展开了的
		'''
		matrix = Matrix(matrix)
		for nrow in range(row, row + height):
			for ncol in range(col, col + width):
				# noinspection PyTypeChecker
				yield matrix[nrow][ncol]

	@staticmethod
	def fold_to(matrix: Iterable[Iterable[float]], row: int, col: int, height: int, width: int, unfolded: Iterable[float]):
		'''
		把展开了的折叠到矩阵中
		:param matrix: 到的矩阵
		:param row: 的第 行 (大块)
		:param col: 的第 列 (大块)
		:param height: 高
		:param width: 宽
		:param unfolded: 展开了的
		:return: 折叠了的
		'''
		unfolded_iter = iter(unfolded)
		for nrow in range(row * height, (row + 1) * height):
			for ncol in range(col * width, (col + 1) * width):
				matrix[nrow][ncol] = next(unfolded_iter)

	def forward(self, inputs: List[ConvolutionImage]) -> List[ConvolutionImage]:
		ret = []
		new_width = self.old_width // self.scale
		new_height = self.old_height // self.scale
		for index, input_matrix in enumerate(inputs):
			append = np.zeros((new_height, new_width))
			for row in range(new_height):
				for col in range(new_width):
					append[row][col] = self.pooling_func(
						ColVector(self.unfold(input_matrix, row, col, self.scale, self.scale)),
						index, row, col
					)
			ret.append(ConvolutionImage(append))
		return ret

	def backward(self, deltas: List[ConvolutionImage], learning_rate: float) -> List[Matrix]:
		ret = []
		new_width = self.old_width // self.scale
		new_height = self.old_height // self.scale
		for index, delta in enumerate(deltas):
			append = np.zeros((self.old_height, self.old_width))
			for row in range(new_height):
				for col in range(new_width):
					self.fold_to(
						append, row, col, self.scale, self.scale,
						self.pooling_func_derivative(delta.value[row][col], index, row, col),
					)
			ret.append(ConvolutionImage(append))
		return ret

	def to_value(self):
		return self.old_height, self.old_width, self.scale, self.old_depth

	@classmethod
	def from_value(cls, value):
		return cls(value[0], value[1], value[2], value[3])

	def input_size(self) -> Tuple[Union[int, EqIf], ...]:
		return self.old_depth, self.old_height, self.old_width

	def output_size(self) -> Tuple[Union[int, EqIf], ...]:
		return self.old_depth, self.old_height // self.scale, self.old_width // self.scale


class PoolingLayer_(Layer):
	'''
	池化层
	'''

	def __init__(self, inputs_size: Tuple[int, ...], scales: Tuple[int, ...], mat_height: int):
		if (np.array(inputs_size) % np.array(scales)).any():
			raise ValueError(f'输入的大小{inputs_size}不能被缩放大小{scales}整除')
		self.inputs_size = inputs_size
		self.scales = scales
		self.mat_height = mat_height

	def forward(self, inputs: ConvolutionImageColVector):
		outputs_size = self.output_size()[2:]
		ret = []
		for i in range(self.mat_height):
			append = ConvolutionImage_(np.zeros(outputs_size))
			for big_pos in descartes_product(outputs_size):
				append.value[big_pos] = self.pool(
					[
						inputs.value[(i, 0) + tuple(np.array(k) + np.array(big_pos) * np.array(self.scales))]
						for k in descartes_product(self.scales)
					]
				)
			ret.append([append])
		return ConvolutionImageColVector.from_np_matrix(np.matrix(ret))

	def backward(self, deltas: ConvolutionImageColVector, learning_rate: float):
		output_size = self.output_size()[2:]
		ret = []
		for i in range(self.mat_height):
			append = ConvolutionImage_(np.zeros(self.inputs_size))
			for big_pos in descartes_product(output_size):
				append_sets = self.unpool(
					[
						self.inputs.value[(i, 0) + tuple(np.array(k) + np.array(big_pos) * np.array(self.scales))]
						for k in descartes_product(self.scales)
					],
					deltas.value[(i, 0) + big_pos]
				)
				for index, k in enumerate(descartes_product(self.scales)):
					append.value[tuple(np.array(k) + np.array(big_pos) * np.array(self.scales))] = append_sets[index]
			ret.append([append])
		return ConvolutionImageColVector.from_np_matrix(np.matrix(ret))

	def to_value(self):
		pass

	@classmethod
	def from_value(cls, value):
		pass

	def input_size(self) -> Union[Tuple[Union[int, EqIf], ...], EqIf]:
		return (self.mat_height, 1) + self.inputs_size

	def output_size(self) -> Union[Tuple[Union[int, EqIf], ...], EqIf]:
		return (self.mat_height, 1) + tuple(np.array(self.inputs_size) // np.array(self.scales))

	@abstractmethod
	def pool(self, inputs: List[float]) -> float: return 0.

	@abstractmethod
	def unpool(self, inputs: List[float], delta: float) -> List[float]: return []


class AvgPoolingLayer(PoolingLayer_):
	def pool(self, inputs: List[float]) -> float:
		return sum(inputs) / len(inputs)

	def unpool(self, inputs: List[float], delta: float) -> List[float]:
		return [delta] * len(inputs)


class MaxPoolingLayer(PoolingLayer_):
	def pool(self, inputs: List[float]) -> float:
		return max(inputs)

	def unpool(self, inputs: List[float], delta: float) -> List[float]:
		ret = [0.] * len(inputs)
		ret[inputs.index(max(inputs))] = delta
		return ret


LAYER_NAMES: Dict[Type[Layer], str] = {
	Layer: 'none',
	NeuralNetworks: 'nn',
	ConnectLayer: 'fcn',
	ActivationLayer: 'act',
	UnfoldLayer: 'lay',
	ConvolutionalLayer: 'conv',
	PoolingLayer: 'pool',
}
NAME_LAYERS: Dict[str, Type[Layer]] = {
	w: k for k, w in LAYER_NAMES.items()
}


if __name__ == '__main__':
	random.seed(114514)
	from PIL import Image
	'''ai = NeuralNetworks(
		(
			ConvolutionalLayer(3, 3, 1, 2, 1, 1, 32, 32),
			ActivationLayer(Activation.LEAKY_RELU_POINT5),
			PoolingLayer(32, 32, 2, 2),
			ConvolutionalLayer(3, 3, 2, 4, 1, 1, 16, 16),
			ActivationLayer(Activation.LEAKY_RELU_POINT5),
			PoolingLayer(16, 16, 4, 4),
			ConvolutionalLayer(3, 3, 4, 8, 1, 1, 4, 4),
			ActivationLayer(Activation.LEAKY_RELU_POINT5),
			UnfoldLayer(4, 4, 8),
			ConnectLayer(16, 4 * 4 * 8),
			ActivationLayer(Activation.LEAKY_RELU_POINT5),
			# ConnectLayer(16, 16),
			# ActivationLayer(Activation.LEAKY_RELU_POINT5),
			ConnectLayer(10, 16),
			ActivationLayer(Activation.LEAKY_RELU_POINT5),
		)
	)
	ai.check()'''
	'''
	ai = NeuralNetworks(
		(
			ConvolutionalLayer(3, 3, 1, 2, 1, 1, 32, 32),
			ActivationLayer(Activation.LEAKY_RELU_POINT5),
			PoolingLayer(32, 32, 4, 2),
			ConvolutionalLayer(3, 3, 2, 4, 1, 1, 8, 8),
			ActivationLayer(Activation.LEAKY_RELU_POINT5),
			UnfoldLayer(8, 8, 4),
			ConnectLayer(2, 8 * 8 * 4),
		)
	)
	ai.check()
	# '''
	'''def train_ai(inputs_, targets_: ColVector):
		ret = .0
		for _ in range(4):
			outputs: ColVector = ai.forward(inputs_)
			ai.train(targets_ - outputs, 0.05)
			# ai.forward(inputs_)
			# ai.train(targets_ - outputs, 0.001)
			ret += (outputs - targets_).square()
		return ret / 4

	for i in range(30):
		loss = 0.
		for img_i in range(1, 16):
			image_o = Image.open(rf'images\nums\0_{img_i}.png').convert('L').resize((32, 32))
			image = image_o.load()
			inputs = [
				ConvolutionImage(
					[
						[(image[x, y] - 127.5) / 128 for x in range(32)]
						for y in range(32)
					]
				)
			]
			loss += train_ai(inputs, ColVector([1, -1]))
		for img_i in range(1, 16):
			image_o = Image.open(rf'images\nums\1_{img_i}.png').convert('L').resize((32, 32))
			image = image_o.load()
			inputs = [
				ConvolutionImage(
					[
						[(image[x, y] - 127.5) / 128 for x in range(32)]
						for y in range(32)
					]
				)
			]
			loss += train_ai(inputs, ColVector([-1, 1]))
		print('ep:', i)
		print('loss:', loss / 32)
		for n in range(2):
			i = random.randrange(1, 16)
			image_o = Image.open(rf'images\nums\{n}_{i}.png').convert('L').resize((32, 32))
			image = image_o.load()
			ret = ai.predict(
				[
					ConvolutionImage(
						[
							[(image[x, y] - 127.5) / 128 for x in range(32)]
							for y in range(32)
						]
					)
				]
			)
			print(ret)
	# '''
	'''
	CATS_PATH = r'images\cats'
	DOGS_PATH = r'images\dogs'
	for cat_path in os.listdir(CATS_PATH):
		cat_path = os.path.join(CATS_PATH, cat_path)
		image = Image.open(cat_path).resize((64, 64)).convert('RGBA').load()
		outputs = ai.forward([ConvolutionImage([[image[x, y][i] for x in range(64)] for y in range(64)]) for i in range(3)])
		ai.train()
	for dog_path in os.listdir(DOGS_PATH):
		dog_path = os.path.join(DOGS_PATH, dog_path)
		image = Image.open(dog_path).resize((64, 64)).convert('RGBA').load()
		outputs = ai.forward([ConvolutionImage([[image[x, y][i] for x in range(64)] for y in range(64)]) for i in range(3)])
		ai.train()'''
	'''outputs = ai.predict([ConvolutionImage(np.zeros((32, 32)))])
	print(outputs)
	ai.train(ColVector([0] * 10) - outputs, 0.01)
	outputs = ai.predict([ConvolutionImage(np.zeros((32, 32)))])
	print(outputs)
	# '''
	'''ai = NeuralNetworks(
		(
			ConvolutionalLayer(3, 3, 1, 2, 1, 1, 16, 16),
			PoolingLayer(16, 16, 4, 2),
			ActivationLayer(Activation.LEAKY_RELU_POINT5),
			ConvolutionalLayer(3, 3, 2, 4, 1, 1, 4, 4),
			PoolingLayer(4, 4, 2, 4),
			UnfoldLayer(2, 2, 4),
			ActivationLayer(Activation.LEAKY_RELU_POINT5),
			ConnectLayer(32, 16),
			ActivationLayer(Activation.ACTIVATION4),
			ConnectLayer(1, 32),
			ActivationLayer(Activation.ACTIVATION4),
		)
	)
	ai.check()

	def get_rand_img():
		ret = ConvolutionImage(np.zeros((16, 16)))
		count = random.randrange(4)
		visited = np.array([[False] * 16] * 16)
		for i in range(count):
			x = random.randrange(1, 15)
			y = random.randrange(1, 15)
			if visited[x][y]:
				count -= 1
				continue
			visited[x][y] = True
			visited[x + 1][y] = True
			visited[x - 1][y] = True
			visited[x][y + 1] = True
			visited[x][y - 1] = True
			visited[x + 1][y + 1] = True
			visited[x - 1][y - 1] = True
			visited[x - 1][y + 1] = True
			visited[x + 1][y - 1] = True
			ret[x][y] = 1
			ret[x + 1][y] = 1
			ret[x - 1][y] = 1
			ret[x][y + 1] = 1
			ret[x][y - 1] = 1
		return [ret], ColVector([count / 4])

	def train(epoches, print_=False):
		image, count = get_rand_img()
		loss = 0.
		outputs = None
		for i in range(epoches):
			outputs = ai.predict(image)
			delta = count - outputs
			# print(
			ai.train(delta, 0.05)
			# )
			loss += delta.square()
		print(f'{loss / epoches:.6f}')
		if print_:
			print('\n'.join(' '.join(f'{j:.1f}' for j in i) for i in image[0]))
			print(f'{count[0]:.5f} {outputs[0]:.5f}')

	print(ai.layers[0].weights)
	for i in range(805):
		train(3)
	train(1, True)
	train(1, True)
	train(1, True)
	train(1, True)
	print(ai.layers[0].weights)
	#'''
	'''conv_layer = ConvolutionalLayer_((10,), (3,), 1, 2)
	print(conv_layer.input_size(), conv_layer.output_size())
	for i in range(256):
		inputs = np.zeros((2, 10))
		r = random.randrange(0, 8)
		is_put = bool(random.randrange(2))
		if is_put:
			inputs[0, r] = 1
			inputs[0, r + 2] = 1
			inputs[1, r + 1] = 0.5
		conv_layer.inputs = ConvolutionImageColVector(inputs)
		print(conv_layer.inputs)
		outputs = conv_layer.forward(conv_layer.inputs)
		print(sum(outputs.value[0][0]), is_put)
		deltas = ConvolutionImageColVector.new_all((1, 8), lambda pos: (is_put - sum(outputs.value[0][0])) / 8)
		conv_layer.backward(deltas, 0.05)
	#'''
