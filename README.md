# WebSearch Chatbot

基于 LangGraph 构建的智能网络搜索聊天机器人，集成通义千问（Qwen）大语言模型和 Tavily 搜索引擎。

## ✨ 特性

- 🤖 **智能对话**：基于通义千问大语言模型的自然语言理解
- 🔍 **实时搜索**：集成 Tavily API，提供实时网络搜索能力
- 🏗️ **工程化架构**：模块化设计，易于扩展和维护
- 📊 **完善日志**：统一的日志系统，方便调试和监控
- ⚙️ **灵活配置**：基于环境变量的配置管理
- 🧪 **测试覆盖**：单元测试和集成测试支持

## 🏗️ 架构设计

```
websearch_chatbot/
├── agent/                    # 核心代理模块
│   ├── __init__.py
│   ├── config.py            # 配置管理
│   ├── graph.py             # LangGraph 状态图定义
│   ├── logger.py            # 日志系统
│   ├── state.py             # 状态定义
│   └── tools/               # 工具模块
│       ├── __init__.py
│       ├── base_tool.py     # 工具基类
│       └── tavily_websearch_tool.py  # Tavily 搜索工具
├── tests/                   # 测试模块
│   ├── test_config.py
│   └── test_tools.py
├── main.py                  # 程序入口
├── pyproject.toml          # 项目配置和依赖
├── .env.example            # 环境变量模板
└── README.md
```

### 核心组件

#### 1. 状态图 (LangGraph)
- **chatbot 节点**：处理用户消息，调用 LLM 生成回复
- **tools 节点**：执行工具调用（如网络搜索）
- **条件边**：根据 LLM 响应智能决定是否需要调用工具

#### 2. 工具系统
- 统一的 `BaseTool` 抽象基类
- 灵活的工具注册机制
- 支持自定义工具扩展

#### 3. 配置管理
- 数据类 (dataclass) 封装配置
- 环境变量自动加载
- 配置验证机制

## 🚀 快速开始

### 环境要求

- Python 3.12+
- pip 或其他包管理工具

### 安装

1. **克隆项目**（或直接在项目目录）

2. **安装依赖**
```bash
pip install -e .
```

3. **配置环境变量**

复制 `.env.example` 为 `.env` 并填入你的 API 密钥：

```bash
cp .env.example .env
```

编辑 `.env` 文件：

```env
# LLM Configuration (DashScope/Qwen)
DASHSCOPE_API_KEY=your_dashscope_api_key_here
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# Tavily Search Configuration
TAVILY_API_KEY=your_tavily_api_key_here
```

### 运行

#### 方式 1: 交互式命令行

```bash
python main.py
```

#### 方式 2: LangGraph Dev 服务器

```bash
langgraph dev
```

访问 LangGraph Studio 进行可视化调试。

## 🔧 开发指南

### 安装开发依赖

```bash
pip install -e ".[dev]"
```

### 运行测试

```bash
# 运行所有测试
pytest

# 运行特定测试文件
pytest tests/test_config.py

# 显示覆盖率
pytest --cov=agent
```

### 代码格式化

```bash
# 使用 black 格式化代码
black .

# 使用 ruff 检查代码质量
ruff check .
```

### 添加自定义工具

1. 在 `agent/tools/` 创建新工具类，继承 `BaseTool`：

```python
from agent.tools.base_tool import BaseTool

class MyCustomTool(BaseTool):
    def _validate_config(self):
        # 验证配置
        pass

    def get_langchain_tool(self):
        # 返回 LangChain 工具实例
        pass

    def execute(self, *args, **kwargs):
        # 实现工具逻辑
        pass

    @property
    def name(self):
        return "my_tool"

    @property
    def description(self):
        return "工具描述"
```

2. 在 `agent/graph.py` 的 `_setup_tools()` 方法中注册工具：

```python
def _setup_tools(self) -> list:
    tools = []

    # 添加你的工具
    my_tool = MyCustomTool()
    tools.append(my_tool.get_langchain_tool())

    return tools
```

## 📝 配置选项

### 环境变量

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `DASHSCOPE_API_KEY` | 通义千问 API 密钥 | 必填 |
| `DASHSCOPE_BASE_URL` | 通义千问 API 端点 | 必填 |
| `LLM_MODEL` | LLM 模型名称 | `qwen-plus-latest` |
| `LLM_TEMPERATURE` | 温度参数 | `0.7` |
| `LLM_MAX_TOKENS` | 最大 token 数 | `2000` |
| `TAVILY_API_KEY` | Tavily API 密钥 | 必填 |
| `TAVILY_MAX_RESULTS` | 搜索结果数量 | `5` |
| `TAVILY_SEARCH_DEPTH` | 搜索深度 | `basic` |
| `DEBUG` | 调试模式 | `false` |
| `LOG_LEVEL` | 日志级别 | `INFO` |

## 🧪 测试

项目包含完整的单元测试：

- `tests/test_config.py` - 配置管理测试
- `tests/test_tools.py` - 工具模块测试

运行测试并查看覆盖率：

```bash
pytest --cov=agent --cov-report=html
```

## 📚 技术栈

- **LangGraph** - 状态图编排框架
- **LangChain** - LLM 应用开发框架
- **通义千问 (Qwen)** - 大语言模型
- **Tavily** - 网络搜索 API
- **pytest** - 测试框架

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License

## 🙏 致谢

本项目基于 [LangGraph 官方教程](https://langchain-ai.github.io/langgraph/) 开发。
