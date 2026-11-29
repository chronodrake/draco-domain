#include "network.hpp"
#include <stdexcept>

#ifdef DRAGON_WITH_ONNX
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <onnxruntime_c_api.h>
#include <windows.h>

namespace dragon {
namespace {
// 一次批量推理使用的会话和张量均由这里持有，释放次序与创建次序相反
struct Session {
	HMODULE library{};
	const OrtApi *api{};
	OrtEnv *environment{};
	OrtSessionOptions *options{};
	OrtSession *session{};
	OrtMemoryInfo *memory{};
	OrtValue *input{};
	OrtValue *output{};
	OrtTensorTypeAndShapeInfo *shape{};

	// 释放已成功创建的对象，包括初始化中途失败的会话
	~Session()
	{
		if (this->api) {
			this->api->ReleaseTensorTypeAndShapeInfo(this->shape);
			this->api->ReleaseValue(this->output);
			this->api->ReleaseValue(this->input);
			this->api->ReleaseMemoryInfo(this->memory);
			this->api->ReleaseSession(this->session);
			this->api->ReleaseSessionOptions(this->options);
			this->api->ReleaseEnv(this->environment);
		}
		if (this->library)
			FreeLibrary(this->library);
	}

	// 把运行时状态转换为携带原始诊断文字的异常，并释放状态对象
	void check(OrtStatus *status) const
	{
		if (!status)
			return;
		std::string error = this->api->GetErrorMessage(status);
		this->api->ReleaseStatus(status);
		throw std::runtime_error(error);
	}

	// 加载随程序部署的运行库，准备 CPU 或 DirectML 执行提供程序
	void open(const std::filesystem::path &model, bool directMl)
	{
		this->library = LoadLibraryExW(L"onnxruntime.dll", nullptr, LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
		if (!this->library)
			throw std::runtime_error("Cannot load onnxruntime.dll");
		auto getBase = reinterpret_cast<decltype(&OrtGetApiBase)>(GetProcAddress(this->library, "OrtGetApiBase"));
		if (!getBase || !(this->api = getBase()->GetApi(ORT_API_VERSION)))
			throw std::runtime_error("Incompatible ONNX Runtime version");
		this->check(this->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "dragon", &this->environment));
		this->check(this->api->CreateSessionOptions(&this->options));
		if (directMl) {
			using AddDirectMl = OrtStatus *(ORT_API_CALL *)(OrtSessionOptions *, int);
			auto add = reinterpret_cast<AddDirectMl>(GetProcAddress(this->library, "OrtSessionOptionsAppendExecutionProvider_DML"));
			if (!add)
				throw std::runtime_error("This ONNX Runtime build lacks DirectML");
			this->check(this->api->DisableMemPattern(this->options));
			this->check(this->api->SetSessionExecutionMode(this->options, ORT_SEQUENTIAL));
			this->check(add(this->options, 0));
		}
		this->check(this->api->CreateSession(this->environment, model.c_str(), this->options, &this->session));
	}
};
} // namespace

// 将输入缓冲作为二维浮点张量传给会话，检查输出维数、数据类型和行数后复制计算结果
Tensor runOnnx(const std::filesystem::path &model, const Tensor &features, bool directMl)
{
	Session runtime;
	runtime.open(model, directMl);
	const OrtApi &api = *runtime.api;
	runtime.check(api.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &runtime.memory));
	int64_t dimensions[]{static_cast<int64_t>(features.rows), static_cast<int64_t>(features.columns)};
	runtime.check(api.CreateTensorWithDataAsOrtValue(runtime.memory, const_cast<float *>(features.values.data()), features.values.size() * sizeof(float),
													 dimensions, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &runtime.input));
	const char *inputName = "features";
	const char *outputName = "appearance";
	const OrtValue *inputs[]{runtime.input};
	runtime.check(api.Run(runtime.session, nullptr, &inputName, inputs, 1, &outputName, 1, &runtime.output));
	runtime.check(api.GetTensorTypeAndShape(runtime.output, &runtime.shape));
	size_t rank = 0;
	runtime.check(api.GetDimensionsCount(runtime.shape, &rank));
	ONNXTensorElementDataType type;
	runtime.check(api.GetTensorElementType(runtime.shape, &type));
	if (rank != 2 || type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
		throw std::runtime_error("Expected a two-dimensional float output");
	runtime.check(api.GetDimensions(runtime.shape, dimensions, 2));
	if (dimensions[0] != static_cast<int64_t>(features.rows) || dimensions[1] != 4)
		throw std::runtime_error("Unexpected ONNX output dimensions");
	void *data = nullptr;
	runtime.check(api.GetTensorMutableData(runtime.output, &data));
	const auto *values = static_cast<const float *>(data);
	return {features.rows, 4, {values, values + features.rows * 4}};
}
} // namespace dragon
#else
namespace dragon {
// 在未配置 ONNX Runtime 开发头文件的构建中报告能力缺失，调用方会选择本机计算回退
Tensor runOnnx(const std::filesystem::path &, const Tensor &, bool)
{
	throw std::runtime_error("Configure DRAGON_ONNX_INCLUDE to enable ONNX inference");
}
} // namespace dragon
#endif
