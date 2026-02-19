import itertools
import random
import time
from ctypes import c_float, _SimpleCData
from math import exp
from typing import Callable, Iterable, Union, overload, Any, Tuple, Generator, Optional
if False:
	from warnings import deprecated

import numba
import numpy as np

exec('deprecated = lambda x: x')


DEBUG = True

NUMBER_TYPES = int, float, _SimpleCData, np.number


def sigmoid(x: float) -> float: return (use(x), 0.)[1]
def sigmoid_derivative(x: float) -> float: return (use(x), 0.)[1]
def relu(x: float) -> float: return (use(x), 0.)[1]
def relu_derivative(x: float) -> float: return (use(x), 0.)[1]
def asinh(x: float) -> float: return (use(x), 0.)[1]
def asinh_derivative(x: float) -> float: return (use(x), 0.)[1]
def point_mul_at(a: np.matrix, b: np.matrix, row: int, col: int): return (use(a, b, row, col), 0.)[1]
def pos_add_at(a: np.matrix, b: np.matrix, row: int, col: int): use(a, b, row, col)
def local_every_mul(a: Union[np.matrix, np.ndarray], b: float, row: int, col: int, height: int, width: int): return (use(a, b, row, col, height, width), np.array([]))[1]


@numba.njit
def activation_1(x: float):
	if x < 0:
		if x <= -1:
			return 0
		x += 1
		return x * x * x * (1 / 6)
	if x >= 1:
		return x
	x -= 1
	return x + 1 - x * x * x * (1 / 6)


@numba.njit
def activation_1_derivative(x: float):
	if x < 0:
		if x <= -1:
			return 0
		x += 1
		return x * x * .5
	if x >= 1:
		return 1
	x -= 1
	return 1 - x * x * .5


@numba.njit
def activation_2(x: float):
	if x < 0:
		x = 1 - x
		return .5 / (x * x)
	x += 1
	return 1 - .5 / (x * x)


@numba.njit
def activation_2_derivative(x: float):
	if x < 0:
		return .5 / (1 - x)
	return x + .5 / (1 + x)


@numba.njit
def activation_3(x: float):
	if x < -.45:
		return -54 / (100 * x - 45) - 1
	if x > +.45:
		return -54 / (100 * x + 45) + 1
	return x - 400 / 729 * x * x * x


@numba.njit
def activation_3_derivative(x: float):
	if x < -.45:
		v = x * 20 - 9
		return 216 / (v * v)
	if x > +.45:
		v = x * 20 + 9
		return 216 / (v * v)
	return 1 - 400 / 243 * x * x


@numba.njit
def activation_4(x: float):
	if x < 0:
		return 1 - np.sqrt(1 - 2 * x)
	return .5 / (x + 1) + 1.5 * x - .5


@numba.njit
def activation_4_derivative(x: float):
	if x < 0:
		return 1 / np.sqrt(1 - 2 * x)
	return 1.5 - .5 / (x + 1) * (x + 1)


def activation_5(k: float):
	k -= 1

	@numba.njit
	def func(k_: float, x: float):
		return (1 + k_ / (exp(x) + 1)) * x

	def activation_5(x: float):
		return func(k, x)

	activation_5(0)
	return activation_5


def activation_5_derivative(k: float):
	k -= 1

	@numba.njit
	def func(k_: float, x: float):
		exp_x = exp(x)
		return 1 + k_ * (exp_x * (1 - x) + 1) / ((exp_x + 1) * (exp_x + 1))

	def activation_5_derivative(x: float):
		return func(k, x)

	activation_5_derivative(0)
	return activation_5_derivative


@numba.njit
def sigmoid(x: float):
	return 1 / (np.exp(-x) + 1)


@numba.njit
def sigmoid_derivative(x: float):
	val = sigmoid(x)
	return val * (1 - val)


@numba.njit
def relu(x: float):
	return x if x > 0 else 0


@numba.njit
def relu_derivative(x: float):
	return 1 if x > 0 else 0


@numba.njit
def asinh(x: float):
	return np.arcsinh(x)


@numba.njit
def asinh_derivative(x: float):
	return 1 / np.sqrt(x * x + 1)


def leaky_relu(k: float):
	@numba.njit
	def func(k_: float, x: float):
		return x if x > 0 else k_ * x

	def leaky_relu(x: float):
		return func(k, x)

	leaky_relu(0)
	return leaky_relu


def leaky_relu_derivative(k: float):
	@numba.njit
	def func(k_: float, x: float):
		return 1 if x > 0 else k_

	def leaky_relu_derivative(x: float):
		return func(k, x)

	leaky_relu_derivative(0)
	return leaky_relu_derivative


def clip(x: float):
	if abs(x) > float(1 << 64):
		raise OverflowError
	return min(float(1 << 64), max(-float(1 << 64), x))


def rangelen(x):
	return range(len(x))


def descartes_product(sizes: Tuple[int, ...]) -> Generator[Tuple[int, ...], Any, None]:
	for indexes in itertools.product(*(range(i) for i in sizes)):
		yield indexes


def lst2str(lst: Union[np.ndarray, np.float32, list]):
	if isinstance(lst, (np.ndarray, list)):
		return '[' + ', '.join(lst2str(l) for l in lst) + ']'
	if isinstance(lst, np.float32):
		return str(lst)
	return repr(lst)


class EqIf:
	def __init__(self, func):
		self.func = func

	def __eq__(self, other):
		return self.func(other)

	def __ne__(self, other):
		return not self.func(other)

	ALL_EQ: "EqIf"


EqIf.ALL_EQ = EqIf(lambda x: True)


class Tensor:
	__slots__ = ('value',)

	def __init__(self, val: Union[Iterable[Iterable[float]], np.array, "Tensor"]):
		if isinstance(val, Tensor):
			if isinstance(val, VectorMatrix):
				self.value = np.array(val)
			else:
				self.value: np.ndarray = val.value
		else:
			self.value = np.array(val, c_float)
		if not all(self.value.shape):
			raise ValueError(f'张亮的形状{self.value.shape}之中有0')

	def __repr__(self):
		return f'{type(self).__name__}({lst2str(self.value)})'

	def __eq__(self, other: "Tensor"):
		if not isinstance(other, Tensor):
			if hasattr(other, '__eq__'):
				return other == self
			raise TypeError
		if self.size != other.size:
			return False
		# noinspection PyUnresolvedReferences
		return (self.value == other.value).all()

	def __add__(self, other: "Tensor"):
		if not isinstance(other, Tensor):
			raise TypeError
		if self.size != other.size:
			raise ValueError(f'左张亮的大小是{self.size} 右则是{other.size} 没法加')
		return type(self)(Tensor(self.value + other.value))

	def __sub__(self, other: "Tensor"):
		if not isinstance(other, Tensor):
			raise TypeError
		if self.size != other.size:
			raise ValueError(f'左张亮的大小是{self.size} 右则是{other.size} 没法减')
		return type(self)(Tensor(self.value - other.value))

	def __neg__(self):
		return type(self)(Tensor(-self.value))

	def __mul__(self, other: float):
		if not isinstance(other, NUMBER_TYPES):
			raise ValueError(f'other的类型是{type(other).__name__}, 不是个标量。')
		return type(self)(Tensor(self.value * other))

	def __rmul__(self, other: float):
		return self.__mul__(other)

	def __truediv__(self, other: float):
		if not isinstance(other, NUMBER_TYPES):
			raise ValueError(f'other的类型是{type(other).__name__}, 不是个标量。')
		return type(self)(Tensor(self.value / other))

	@property
	def size(self):
		return self.value.shape

	@property
	def len_size(self):
		return len(self.size)

	@classmethod
	def zero(cls, size: Tuple[int, ...]):
		return cls(Tensor(np.zeros(size, c_float)))

	@staticmethod
	def map(func: Callable, *arrs: np.ndarray,):
		if len(arrs[0].shape) == 0:
			return func(*(arr.tolist() for arr in arrs))
		for arr in arrs:
			if arr.shape != arrs[0].shape:
				raise ValueError(f'arr的形状{arr.shape}和{arrs[0].shape}不一样。')
		ret = np.zeros(arrs[0].shape)
		for i in rangelen(arrs[0]):
			ret[i] = Tensor.map(func, *(arr[i] for arr in arrs))
		return ret

	@classmethod
	def new_all(
			cls,
			size: Tuple[int, ...],
			init: Callable[[Tuple[int, ...]], float] = lambda pos: 0.
	):
		ret = np.zeros(size)
		for pos in descartes_product(size):
			ret[tuple(pos)] = init(tuple(pos))
		return cls(ret)


class Matrix(Tensor):
	# __slots__ = ('value',)

	def __init__(self, val: Union[Iterable[Iterable[float]], np.array, "Tensor"]):
		...
		'''if isinstance(val, Matrix):
			self.value = val.value
		else:
			self.value = np.array(val, c_float)
		if not (self.height and self.width):
			raise ValueError(f'矩阵的宽和高{self.height}之中有0')'''
		super().__init__(val)
		if DEBUG:
			if self.len_size != 2:
				raise ValueError(f'张亮的形状{self.size}的维数错误, 不能变成矩阵。')
			if not isinstance(self.value[0][0], NUMBER_TYPES):
				raise ValueError(f'自己的元素的类型是{type(self.value[0][0]).__name__}, 不是个标量。')

	def __repr__(self):
		return f'{type(self).__name__}({[list(x) for x in self.value]})'

	def __add__(self, other: "Matrix"):
		if not isinstance(other, Matrix):
			raise TypeError
		if self.width != other.width or self.height != other.height:
			raise ValueError(f'左矩阵的大小是{self.size} 右则是{other.size} 没法加')
		return type(self)(Matrix(self.value + other.value))

	def __sub__(self, other: "Matrix"):
		if not isinstance(other, Matrix):
			raise TypeError
		if self.width != other.width or self.height != other.height:
			raise ValueError(f'左矩阵的大小是{self.size} 右则是{other.size} 没法减')
		return type(self)(Matrix(self.value - other.value))

	def __neg__(self):
		return type(self)(Matrix(-self.value))

	def __rmul__(self, other: float):
		if isinstance(other, NUMBER_TYPES):
			return self * other
		else:
			raise TypeError(f'矩阵{self}的左乘数是{other}, 类型是{type(other).__name__}, 不是个标量。')

	def __truediv__(self, other: float):
		return type(self)(Matrix(self.value / other))

	@overload
	def __mul__(self: "RowVector", other: "Matrix") -> "RowVector": ...
	@overload
	def __mul__(self: "Matrix", other: "ColVector") -> "ColVector": ...
	@overload
	def __mul__(self, other: Union[float, "Matrix"]) -> "Matrix": ...

	def __mul__(self, other: Union[float, "Matrix"]):
		if isinstance(other, NUMBER_TYPES):
			matrix = self.value * other
			if np.isinf(matrix).any():
				for array in matrix:
					for i in range(len(array)):
						array[i] = clip(array[i])
			return type(self)(Matrix(matrix))
		ret_type = Matrix
		if isinstance(self, RowVector) and not isinstance(other, VectorMatrix):
			ret_type = RowVector
		if not isinstance(self, VectorMatrix) and isinstance(other, ColVector):
			ret_type = ColVector
		if self.width != other.height:
			raise ValueError(f'左矩阵和右矩阵的宽和高分别是{self.size}和{other.size} 没法乘')
		matrix = self.value @ other.value
		if np.isinf(matrix).any():
			for array in matrix:
				for i in range(len(array)):
					array[i] = clip(array[i])
		if DEBUG:
			if np.isnan(matrix).any():
				raise OverflowError('有个数是NaN啦!')
			if np.isinf(matrix).any():
				raise OverflowError('有个数是Inf啦!')
		return ret_type(Matrix(matrix))

	def __pow__(self, other: int):
		if self.width != self.height:
			raise ValueError(f'矩阵的大小是{self.size} 不是方阵 没法乘方')
		return Matrix(np.matrix(self.value) ** other)

	def __getitem__(self, item) -> np.ndarray:
		return self.value[item]

	def __iter__(self):
		return iter(self.value)

	@classmethod
	def zero(cls, size: Tuple[int, int]):
		return cls(Matrix(np.zeros(size, c_float)))

	@staticmethod
	def unit(size: int):
		return Matrix([[i == j for i in range(size)] for j in range(size)])

	@property
	def width(self):
		return self.value.shape[1]

	@property
	def height(self):
		return self.value.shape[0]

	@classmethod
	def new_all(
			cls,
			height: int, width: int,
			init: Union[Callable[[int, int], float], Callable[[Any], float]] = lambda x, y: 0.
	):
		return cls(
			np.matrix(
				np.array(
					[
						[init(x, y) for x in range(width)]
						for y in range(height)
					],
					c_float
				)
			)
		)

	def det(self):
		raise NotImplementedError

	# noinspection PyPep8Naming
	@property
	def T(self):
		return Matrix([[self.value[j][i] for j in range(self.height)] for i in range(self.width)])

	@staticmethod
	def every_map(func: Callable[[float], float]):
		# # noinspection PyTypeChecker
		return lambda matrix: type(matrix)(
			Matrix(
				[
					[
						func(matrix.value[i][j])
						for j in range(matrix.width)
					]
					for i in range(matrix.height)
				]
			)
		)


class VectorMatrix(Matrix):
	def square(self) -> float:
		return sum(i * i for i in self)


class RowVector(VectorMatrix):
	def __init__(self, value: Union[Iterable[float], Matrix]):
		if isinstance(value, Tensor) and not isinstance(value, Matrix):
			if DEBUG:
				if value.len_size > 2:
					raise ValueError(f'张亮的维数大于2, 不能变成向量。')
				if value.len_size < 1:
					raise ValueError(f'张亮的维数小于1, 不能变成向量。')
			if value.len_size == 2:
				value = Matrix(value)
			elif value.len_size == 1:
				value = value.value
		if isinstance(value, Matrix):
			self.value = value.value
			if value.height != 1:
				raise ValueError(f'右矩阵的行数{value.height}不是1, 不能变成行向量')
		else:
			super().__init__([value])

	def __repr__(self):
		return f'{type(self).__name__}({list(self.value[0])})'

	def __getitem__(self, item: int) -> float:
		# noinspection PyTypeChecker
		return self.value[0][item]

	def __iter__(self):
		return iter(self.value[0])

	def __len__(self):
		return self.width

	# noinspection PyMethodOverriding
	@classmethod
	def new_all(
			cls, size: int, init: Callable[[Any], float] = lambda i: 0.
	):
		return cls(
			Matrix(
				np.array(
					[
						[init(i) for i in range(size)]
					],
					c_float
				)
			)
		)

	def to_col(self):
		return ColVector(list(self.value[0]))

	@property
	def T(self):
		return self.to_col()


class ColVector(VectorMatrix):
	def __init__(self, value: Union[Iterable[float], Tensor]):
		if isinstance(value, Tensor) and not isinstance(value, Matrix):
			if DEBUG:
				if value.len_size > 2:
					raise ValueError(f'张亮的维数大于2, 不能变成向量。')
				if value.len_size < 1:
					raise ValueError(f'张亮的维数小于1, 不能变成向量。')
			if value.len_size == 2:
				value = Matrix(value)
			elif value.len_size == 1:
				value = value.value
		if isinstance(value, Matrix):
			self.value = value.value
			if value.width != 1:
				raise ValueError(f'右矩阵的列数{value.width}不是1, 不能变成列向量')
		else:
			super().__init__([[i] for i in value])

	def __repr__(self):
		return f'{type(self).__name__}({[i[0] for i in self.value]})'

	def __getitem__(self, item: int) -> float:
		# noinspection PyTypeChecker
		return self.value[item][0]

	def __iter__(self):
		return iter(i[0] for i in self.value)

	def __len__(self):
		return self.height

	# noinspection PyMethodOverriding
	@classmethod
	def new_all(
			cls, size: int, init: Callable[[Any], float] = lambda i: 0.
	):
		return cls(
			Matrix(
				np.array(
					[
						[init(i)]
						for i in range(size)
					],
					c_float
				)
			)
		)

	def to_row(self):
		return RowVector([i[0] for i in self.value])

	@property
	def T(self):
		return self.to_row()


@deprecated
class ConvolutionImage(Matrix):
	def turn_π(self):
		value = np.zeros(self.size)
		for nr, row in enumerate(reversed(range(self.height))):
			for nc, col in enumerate(reversed(range(self.width))):
				value[nr][nc] = self.value[row][col]
		return ConvolutionImage(value)

	def pad(self, height: int, width: int):
		return ConvolutionImage(pad_matrix(self.value, height, width, height << 1, width << 1))

	def unpad(self, height: int, width: int):
		return ConvolutionImage(unpad_matrix(self.value, height, width, height << 1, width << 1))

	def rpad(self, height: int, width: int):
		return ConvolutionImage(pad_matrix(self.value, 0, 0, height, width))

	def unrpad(self, height: int, width: int):
		return ConvolutionImage(unpad_matrix(self.value, 0, 0, height, width))

	def lpad(self, height: int, width: int):
		return ConvolutionImage(pad_matrix(self.value, height, width, height, width))

	def unlpad(self, height: int, width: int):
		return ConvolutionImage(unpad_matrix(self.value, height, width, height, width))

	@staticmethod
	def convolve_size(
			height1: int, width1: int,
			height2: int, width2: int,
			pad_height: int = 0, pad_width: int = 0,
	):
		return height1 + 1 - height2 + (pad_height << 1), width1 + 1 - width2 + (pad_width << 1)

	def convolve(self, other: "ConvolutionImage"):
		value = np.zeros(self.convolve_size(self.height, self.width, other.height, other.width), c_float)
		for row in range(value.shape[0]):
			for col in range(value.shape[1]):
				value[row][col] = point_mul_at(self.value, other.value, row, col)
		return ConvolutionImage(value)

	def __mul__(self, other: "ConvolutionImage"):
		value = np.zeros(self.convolve_size(self.height, self.width, other.height, other.width), c_float)
		for row in range(value.shape[0]):
			for col in range(value.shape[1]):
				value[row][col] = point_mul_at(self.value, other.value, row, col)
		return ConvolutionImage(value)


class ConvolutionImage_(Tensor):
	def __init__(self, val: Union[Iterable[Iterable[float]], np.array, "Tensor"], is_inner: Optional[None] = None):
		super().__init__(val)
		self.is_inner = is_inner

	def __repr__(self):
		return super().__repr__()[:-1] + f', {self.is_inner})'

	def __mul__(self, other: "ConvolutionImage_"):
		if self.is_inner is None:
			raise ValueError('未设置is_inner')
		if self.is_inner:
			return self.inner_convolve(other)
		else:
			return self.convolve(other)
	
	def turn_π(self):
		value = np.zeros(self.size)
		for indexes in descartes_product(self.size):
			value[np.array(self.size) - np.array(indexes)] = self.value[indexes]
		return type(self)(value)

	def pad(self, pad_width: int):
		return type(self)(np.pad(self.value, pad_width))

	def unpad(self, pad_width: int):
		return type(self)(self.value[tuple(slice(pad_width, -pad_width) for _ in range(self.len_size))])

	@staticmethod
	def inner_convolve_size(size1: Iterable[int], size2: Iterable[int], pad_size: Union[np.ndarray, int] = 0):
		return tuple(np.array(size2) - np.array(size1) + 1 + pad_size * 2)

	@staticmethod
	def convolve_size(size1: Iterable[int], size2: Iterable[int], pad_size: Union[np.ndarray, int] = 0):
		return tuple(np.array(size1) + np.array(size2) - 1 + pad_size * 2)

	def inner_convolve(self, other: "ConvolutionImage_"):
		if self.len_size != other.len_size:
			raise ValueError(f'自己的大小是{self.size}, other的大小是{other.size}, 维数不一样。')
		ret = ConvolutionImage_(np.zeros(ConvolutionImage_.inner_convolve_size(self.size, other.size)))
		for self_indexes in itertools.product(*(range(iv) for i, iv in enumerate(self.size))):
			for other_indexes in itertools.product(
					*(range(self_indexes[j], min(jv, ret.size[j] + self_indexes[j])) for j, jv in enumerate(other.size))
			):
				self_indexes = np.array(self_indexes)
				other_indexes = np.array(other_indexes)
				add_indexes = other_indexes - self_indexes
				if np.less(add_indexes, 0).any(): continue
				if np.greater_equal(add_indexes, ret.size).any(): continue
				ret.value[tuple(add_indexes)] += self.value[tuple(self_indexes)] * other.value[tuple(other_indexes)]
		return ret

	def convolve(self, other: "ConvolutionImage_"):
		if self.len_size != other.len_size:
			raise ValueError(f'自己的大小是{self.size}, other的大小是{other.size}, 维数不一样。')
		ret = ConvolutionImage_(np.zeros(ConvolutionImage_.convolve_size(self.size, other.size)))
		for self_indexes in itertools.product(*(range(iv) for i, iv in enumerate(self.size))):
			for other_indexes in itertools.product(*(range(jv) for j, jv in enumerate(other.size))):
				self_indexes = np.array(self_indexes)
				other_indexes = np.array(other_indexes)
				add_indexes = self_indexes + other_indexes
				if np.less(add_indexes, 0).any(): continue
				if np.greater_equal(add_indexes, ret.size).any(): continue
				ret.value[tuple(add_indexes)] += self.value[tuple(self_indexes)] * other.value[tuple(other_indexes)]
		return ret

	@property
	def inner(self):
		self.is_inner = True
		return self

	@property
	def outer(self):
		self.is_inner = False
		return self


class ConvolutionImageMatrix(Tensor):
	def __init__(self, val: Union[Iterable[Iterable[float]], np.array, "Tensor"], is_inner: Optional[bool] = None):
		super().__init__(val)
		self.is_inner = is_inner

	def __repr__(self):
		return f'{type(self).__name__}({[list(x) for x in self.value]})'

	def __rmul__(self, other: float):
		if isinstance(other, NUMBER_TYPES):
			return self * other
		else:
			raise TypeError(f'矩阵{self}的左乘数是{other}, 类型是{type(other).__name__}, 不是个标量。')

	def __truediv__(self, other: float):
		return type(self)(ConvolutionImageMatrix(self.value / other))

	@overload
	def __mul__(self: "RowVector", other: "ConvolutionImageMatrix") -> "RowVector": ...
	@overload
	def __mul__(self: "ConvolutionImageMatrix", other: "ColVector") -> "ColVector": ...
	@overload
	def __mul__(self, other: Union[float, "ConvolutionImageMatrix"]) -> "Matrix": ...

	def __mul__(self, other: Union[float, "ConvolutionImageMatrix"]):
		if isinstance(other, NUMBER_TYPES):
			matrix = self.value * other
			if np.isinf(matrix).any():
				for array in matrix:
					for i in range(len(array)):
						array[i] = clip(array[i])
			return type(self)(ConvolutionImageMatrix(matrix))
		ret_type = ConvolutionImageMatrix
		if isinstance(self, ConvolutionImageRowVector) and not isinstance(other, ConvolutionImageVectorMatrix):
			ret_type = ConvolutionImageRowVector
		if not isinstance(self, ConvolutionImageVectorMatrix) and isinstance(other, ConvolutionImageColVector):
			ret_type = ConvolutionImageColVector
		if self.width != other.height:
			raise ValueError(f'左矩阵和右矩阵的宽和高分别是{self.height, self.width}和{other.height, other.width} 没法乘')
		to_matrix_self = self.to_np_matrix()
		a = to_matrix_self
		b = other.to_np_matrix()
		t_ = a @ b
		matrix = ConvolutionImageMatrix.from_np_matrix(t_)
		if np.isinf(matrix.value).any():
			for array in matrix:
				for i in range(len(array)):
					array[i] = clip(array[i])
		if DEBUG:
			if np.isnan(matrix.value).any():
				raise OverflowError('有个数是NaN啦!')
			if np.isinf(matrix.value).any():
				raise OverflowError('有个数是Inf啦!')
		return ret_type(matrix)
		# return ret_type(ConvolutionImageMatrix(matrix))

	def __getitem__(self, item) -> np.ndarray:
		return self.value[item]

	def __iter__(self):
		return iter(self.value)

	@property
	def width(self):
		return self.value.shape[1]

	@property
	def height(self):
		return self.value.shape[0]

	# noinspection PyPep8Naming
	@property
	def T(self):
		return ConvolutionImageMatrix([[self.value[j][i] for j in range(self.height)] for i in range(self.width)])

	def to_np_matrix(self):
		# noinspection PyTypeChecker
		return np.matrix(list(list(ConvolutionImage_(vj, self.is_inner) for vj in vi) for vi in self.value), ConvolutionImage_)

	@classmethod
	def from_np_matrix(cls, matrix: np.matrix):
		return cls(ConvolutionImageMatrix(np.array(list(list(vj.value for vj in vi) for vi in np.array(matrix)))))

	@property
	def inner(self):
		self.is_inner = True
		return self

	@property
	def outer(self):
		self.is_inner = False
		return self


class ConvolutionImageVectorMatrix(ConvolutionImageMatrix): ...


class ConvolutionImageRowVector(ConvolutionImageVectorMatrix):
	def __init__(self, value: Union[Iterable[ConvolutionImage_], Tensor], is_inner: Optional[bool] = None):
		if isinstance(value, Tensor):
			value = ConvolutionImageMatrix(value)
		if isinstance(value, ConvolutionImageMatrix):
			self.value = value.value
			if value.height != 1:
				raise ValueError(f'右矩阵的行数{value.height}不是1, 不能变成行向量')
		else:
			super().__init__([value], is_inner)
		if self.height != 1:
			raise ValueError(f'自己的行数{self.height}不是1, 不能变成行向量')

	def __repr__(self):
		return f'{type(self).__name__}({lst2str(self.value[0])})'

	def __getitem__(self, item: int) -> float:
		# noinspection PyTypeChecker
		return self.value[0][item]

	def __iter__(self):
		return iter(self.value[0])

	def __len__(self):
		return self.width

	def to_col(self):
		return ConvolutionImageColVector(list(self.value[0]))

	@property
	def T(self):
		return self.to_col()


class ConvolutionImageColVector(ConvolutionImageVectorMatrix):
	def __init__(self, value: Union[Iterable[ConvolutionImage_], Tensor], is_inner: Optional[bool] = None):
		if isinstance(value, Tensor):
			value = ConvolutionImageMatrix(value)
		if isinstance(value, ConvolutionImageMatrix):
			self.value = value.value
			if value.width != 1:
				raise ValueError(f'右矩阵的列数{value.width}不是1, 不能变成列向量')
		else:
			super().__init__([[i] for i in value], is_inner)
		if self.width != 1:
			raise ValueError(f'自己的列数{self.width}不是1, 不能变成列向量')

	def __repr__(self):
		return f'{type(self).__name__}({lst2str([i[0] for i in self.value])})'

	def __getitem__(self, item: int) -> float:
		# noinspection PyTypeChecker
		return self.value[item][0]

	def __iter__(self):
		return iter(i[0] for i in self.value)

	def __len__(self):
		return self.height

	def to_row(self):
		return ConvolutionImageRowVector(list(i[0] for i in self.value))

	@property
	def T(self):
		return self.to_row()


def pad_matrix(matrix: np.ndarray, y: int, x: int, height: int, width: int):
	ret = np.zeros((matrix.shape[0] + height, matrix.shape[1] + width), c_float)
	for i in range(matrix.shape[0]):
		for j in range(matrix.shape[1]):
			ret[y + i][x + j] = matrix[i][j]
	return ret


def unpad_matrix(matrix: np.ndarray, y: int, x: int, height: int, width: int):
	ret = np.zeros((matrix.shape[0] - height, matrix.shape[1] - width), c_float)
	for i in range(ret.shape[0]):
		for j in range(ret.shape[1]):
			ret[i][j] = matrix[y + i][x + j]
	return ret


@numba.njit
def point_mul_at(a: Union[np.matrix, np.ndarray], b: Union[np.matrix, np.ndarray], row: int, col: int):
	ret = 0.
	for i in range(len(b)):
		an_row = a[row + i]
		for j in range(len(b[0])):
			ret += an_row[col + j] * b[i][j]
	return ret


@numba.njit
def pos_add_at(a: Union[np.matrix, np.ndarray], b: Union[np.matrix, np.ndarray], row: int, col: int):
	for i in range(len(b)):
		an_row = a[row + i]
		for j in range(len(b[0])):
			an_row[col + j] += b[i][j]


@numba.njit
def local_every_mul(a: Union[np.matrix, np.ndarray], b: float, row: int, col: int, height: int, width: int):
	ret = np.array([[0.] * width] * height)
	for nrow in range(height):
		for ncol in range(width):
			ret[nrow][ncol] = a[row + nrow][col + ncol] * b
	return ret


rand_0_to_1 = lambda *args: random.uniform(0, 1)
rand_0_to_k = lambda k: lambda *args: random.uniform(0, k)
rand_nk_to_k = lambda k: lambda *args: random.uniform(-k, k)


activation_1(0)
activation_1_derivative(0)
activation_2(0)
activation_2_derivative(0)
activation_3(0)
activation_3_derivative(0)
activation_4(0)
activation_4_derivative(0)

if __name__ == '__main__':
	'''m1 = Matrix([[0, 1], [1, 1]])
	m2 = ColVector.new_all(2, rand_0_to_1)
	print(m1, m1._T)
	a = m1 * m2
	print(m1 ** 64 * m2)
	# '''
	'''lib = ctypes.WinDLL('.\\lib.so')
	lib.activation.argtypes = ctypes.c_double,
	lib.activation.restype = ctypes.c_double
	c_activation = lib.activation
	# 测试之后发现c++写的比py(没有numba.jit)写的都慢, 调用需要的时间太长。'''
