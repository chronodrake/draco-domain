#include "data/package.hpp"
#include <iostream>

// 将场景转换成预先分块并带校验值的资源包，以后加载时可跳过网格简化和图像解码
int wmain(int count, wchar_t **arguments)
{
	try {
		if (count != 4)
			throw std::invalid_argument("Usage: dragonCook SCENE MODEL OUTPUT.drscene");
		auto scene = dragon::loadScene(arguments[1], arguments[2]);
		if (dragon::writePackage(scene, arguments[3]))
			std::cout << "Wrote scene package\n";
		else
			std::cout << "Package is current\n";
		return 0;
	}
	catch (const std::exception &error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
