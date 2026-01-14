// cd "D:\C\CLion 2025.2\bin\mingw\bin"

// .\g++ -fPIC -shared -o D:\拖地\Python程序\ei_ai\lib.so D:\拖地\Python程序\ei_ai\c\lib.cpp

constexpr double SIX_FIRST = 1. / 6;

extern "C" double activation(double x) {
	if (x < 0) {
		++x;
		return x * x * x * SIX_FIRST;
	}
	--x;
	return x + 1 - x * x * x * SIX_FIRST;
}
