import random

import numpy as np

import core
import network
from core import ConvolutionImageColVector
from network import Activation

random.seed(114514)
ai = network.NeuralNetworks()
ai.add_layer(network.ConvolutionalLayer_((20, 20), (3, 3), 3, 2))
ai.add_layer(network.ActivationLayer(Activation.LEAKY_RELU_POINT5))
ai.add_layer(network.MaxPoolingLayer((18, 18), (18, 18), 3))


def rand_pos():
	return random.randrange(18), random.randrange(18)


for i in range(100):
	inputs = core.ConvolutionImageColVector(np.zeros((2, 20, 20)))
	rand = random.randrange(8)
	if rand & 1:
		x, y = rand_pos()
		inputs.value[0, 0, x + 1, y + 0] += 1
		inputs.value[0, 0, x + 0, y + 1] += 1
		inputs.value[0, 0, x + 1, y + 2] += 1
		inputs.value[0, 0, x + 2, y + 1] += 1
	if rand & 2:
		x, y = rand_pos()
		inputs.value[0, 0, x + 0, y + 0] += 1
		inputs.value[0, 0, x + 1, y + 1] += .5
		inputs.value[0, 0, x + 0, y + 2] += 1
		inputs.value[1, 0, x + 2, y + 0] += 1
		inputs.value[1, 0, x + 1, y + 1] += .5
		inputs.value[1, 0, x + 2, y + 2] += 1
	if rand & 4:
		x, y = rand_pos()
		inputs.value[0, 0, x + 0, y + 0] += .5
		inputs.value[0, 0, x + 2, y + 0] += .5
		inputs.value[0, 0, x + 0, y + 2] += .5
		inputs.value[0, 0, x + 2, y + 2] += .5
		inputs.value[1, 0, x + 1, y + 1] += 1

	outputs = ai.forward(inputs)
	print(f'{rand:0>3b}', [i[0][0][0] for i in outputs.value])
	targets = ConvolutionImageColVector(np.zeros((3, 1, 1)))
	targets.value[0, 0, 0, 0] = bool(rand & 1)
	targets.value[1, 0, 0, 0] = bool(rand & 2)
	targets.value[2, 0, 0, 0] = bool(rand & 4)
	grad = ai.backward(targets - outputs, 0.1)

print(ai.layers[0].weights, ai.layers[0].biases)
