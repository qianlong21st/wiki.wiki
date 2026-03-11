# 2.1 Python插件机制原理
Python 的 entry_points机制是 setuptools​ 提供的一个包元数据功能，允许包在安装时声明可被其他程序发现和使用的接口。其核心原理是基于元数据的插件发现系统。
一、工作原理
1. 元数据存储
当通过 pip install package安装包时：
包的元数据存储在 site-packages/目录下的 .dist-info/或 .egg-info/文件夹中
entry_points信息存储在 entry_points.txt文件中
这个文件是纯文本格式，包含插件组和对应入口点的定义
2. 文件结构示例
```
[console_scripts]
vllm = vllm.cli.main:cli

[vllm.platform_plugins]
cuda = vllm.accelerator.cuda:get_accelerator
ascend = vllm_ascend:register
xpu = vllm_xpu:get_accelerator
```
3. 运行时发现机制
Python 的 importlib.metadata模块（Python 3.8+）或 pkg_resources模块（旧版本）可以：
扫描所有已安装包的元数据
解析 entry_points.txt文件
返回结构化的 EntryPoint对象
支持按组（group）过滤和按名称查找
# 2.2 vllm_ascend中扩展的插件
查看vllm-ascend的按照包中的entry_points.txt可以发现其支持如下插件cat entry_points.txt
```
[vllm.general_plugins]
ascend_enhanced_model = vllm_ascend:register_model
ascend_kv_connector = vllm_ascend:register_connector

[vllm.platform_plugins]
ascend = vllm_ascend:register
```
而vllm本身的安装包中仅包含consonle主脚本和vllm.general_plugins
```
[console_scripts]
vllm = vllm.entrypoints.cli.main:main

[vllm.general_plugins]
lora_filesystem_resolver = vllm.plugins.lora_resolvers.filesystem_resolver:register_filesystem_resolver
```
至于vllm.platform_plugins主要支持对外扩展，同时其默认支持的直接实现在了内置函数中。
具体如下builtin_platform_plugins中内置支持了TPU、CUDA、XPU、CPU等的支持
```
builtin_platform_plugins = {
    "tpu": tpu_platform_plugin,
    "cuda": cuda_platform_plugin,
    "rocm": rocm_platform_plugin,
    "xpu": xpu_platform_plugin,
    "cpu": cpu_platform_plugin,
}
```
vllm中一共支持下述general_plugins、io_processor_plugins、platform_plugins、stat_logger_plugins四种插件类型，其中io_processor_plugins尽在v0版本架构中使用。
```
DEFAULT_PLUGINS_GROUP = "vllm.general_plugins"
# IO processor plugins group will be loaded in process0 only
IO_PROCESSOR_PLUGINS_GROUP = "vllm.io_processor_plugins"
# Platform plugins group will be loaded in all processes when
# `vllm.platforms.current_platform` is called and the value not initialized,
PLATFORM_PLUGINS_GROUP = "vllm.platform_plugins"
# Stat logger plugins group will be loaded in process0 only when serve vLLM with
# async mode.
STAT_LOGGER_PLUGINS_GROUP = "vllm.stat_logger_plugins"


def resolve_current_platform_cls_qualname() -> str:
    platform_plugins = load_plugins_by_group(PLATFORM_PLUGINS_GROUP)

def load_general_plugins():
    """WARNING: plugins can be loaded for multiple times in different
    processes. They should be designed in a way that they can be loaded
    multiple times without causing issues.
    """
    global plugins_loaded
    if plugins_loaded:
        return
    plugins_loaded = True

    plugins = load_plugins_by_group(group=DEFAULT_PLUGINS_GROUP)
    # general plugins, we only need to execute the loaded functions
    for func in plugins.values():
        func()


def get_io_processor(
    vllm_config: VllmConfig, plugin_from_init: str | None = None
) -> IOProcessor | None:

    # Load all installed plugin in the group
    multimodal_data_processor_plugins = load_plugins_by_group(
        IO_PROCESSOR_PLUGINS_GROUP
    )


def load_stat_logger_plugin_factories() -> list[StatLoggerFactory]:
    factories: list[StatLoggerFactory] = []

    for name, plugin_class in load_plugins_by_group(STAT_LOGGER_PLUGINS_GROUP).items():
        if not isinstance(plugin_class, type) or not issubclass(
            plugin_class, StatLoggerBase
        ):
            raise TypeError(
                f"Stat logger plugin {name!r} must be a subclass of "
                f"StatLoggerBase (got {plugin_class!r})."
            )

        factories.append(plugin_class)

    return factories
```
# 2.3 vllm中模型注册
模型被vllm分成了如下几个类别
```
_VLLM_MODELS = {
    **_TEXT_GENERATION_MODELS,
    **_EMBEDDING_MODELS,
    **_CROSS_ENCODER_MODELS,
    **_MULTIMODAL_MODELS,
    **_SPECULATIVE_DECODING_MODELS,
    **_TRANSFORMERS_SUPPORTED_MODELS,
    **_TRANSFORMERS_BACKEND_MODELS,
}
```
其中每个类别中又指定了该模型的文件和具体的类:
```
_TEXT_GENERATION_MODELS = {
    # [Decoder-only]
    "AfmoeForCausalLM": ("afmoe", "AfmoeForCausalLM"),
    "ApertusForCausalLM": ("apertus", "ApertusForCausalLM"),
```
下述代码用于将vllm默认支持的模型注册到_ModelRegistry类中的models字典中
```
ModelRegistry = _ModelRegistry(
    {
        model_arch: _LazyRegisteredModel(
            module_name=f"vllm.model_executor.models.{mod_relname}",
            class_name=cls_name,
        )
        for model_arch, (mod_relname, cls_name) in _VLLM_MODELS.items()
    }
)
```
vllm-ascend代码中实现了如下插件：
```
def register():
    """Register the NPU platform."""

    return "vllm_ascend.platform.NPUPlatform"


def register_model():

    from .models import register_model
    register_model()


def register_connector():
    from vllm_ascend.distributed import register_connector
    register_connector()
```
这些插件在setup.py中被注册为可被vllm调用的插件
```
    entry_points={
        "vllm.platform_plugins": ["ascend = vllm_ascend:register"],
        "vllm.general_plugins": [
            "ascend_enhanced_model = vllm_ascend:register_model",
            "ascend_kv_connector = vllm_ascend:register_connector"
        ],
    },
```
比如vllm.general_plugins插件在vllm中是被load_general_plugins加载，具体如下：
```
def load_general_plugins():
    """WARNING: plugins can be loaded for multiple times in different
    processes. They should be designed in a way that they can be loaded
    multiple times without causing issues.
    """
    global plugins_loaded
    if plugins_loaded:
        return
    plugins_loaded = True

    plugins = load_plugins_by_group(group=DEFAULT_PLUGINS_GROUP)
    # general plugins, we only need to execute the loaded functions
    for func in plugins.values():
        func()
```
其初始化的逻辑为：










