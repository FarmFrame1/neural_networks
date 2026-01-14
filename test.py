import ctypes

import numpy


mat = numpy.matrix(
	numpy.array([[0, 1], [1, 1]], ctypes.c_double)
)


print(
	mat ** 8 @ numpy.array([0, 1], ctypes.c_double)
)
