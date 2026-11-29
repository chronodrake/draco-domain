#include "application.hpp"
#include <iostream>

// 解析命令行并启动应用，将文件加载和设备错误转换成可读诊断与进程退出码
int wmain(int count, wchar_t **arguments)
{
	try {
		if (count == 2 && std::wstring_view(arguments[1]) == L"--help") {
			dragon::showHelp();
			return 0;
		}
		dragon::runApplication(dragon::readOptions(count, arguments));
		return 0;
	}
	catch (const std::exception &error) {
		std::cerr << "Error: " << error.what() << '\n';
		return 1;
	}
}
