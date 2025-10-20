# Fact-Guard-Pro

<div align="center">

**基于 LangGraph 的智能事实核查与信息验证系统**

[![Python Version](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-green.svg)](https://github.com/langchain-ai/langgraph)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

</div>

## 📖 项目简介

Fact-Guard-Pro 是一个基于 [LangGraph 官方教程](https://langchain-ai.github.io/langgraph/) 开发的智能事实核查系统，专注于网络信息的真实性验证与深度分析。

> **📌 当前版本说明**：目前项目实现了完整的 CLI 命令行版本，核心架构已经过充分验证和测试。我们欢迎开发者基于此版本进行二次开发，搭建 Web 前后端系统、API 服务或集成到现有应用中。项目采用模块化设计，便于快速集成和扩展。

### 核心能力

- **🔍 多源信息检索**：集成 Tavily 搜索引擎，支持多维度信息搜集
- **🌐 智能网页解析**：集成 ZenRows 网页爬取技术，自动格式化并提取关键信息
- **🤖 AI 驱动分析**：基于通义千问（Qwen）大语言模型的智能推理与判断
- **👤 人机协同验证**：支持人工 Interrupt 机制，在关键决策点引入人类判断
- **📊 深度验证流程**：通过 Command 动态路由，实现深度验证、继续搜索、报告生成等多种工作流
- **📝 结构化报告**：自动生成包含证据链、可信度评估的完整核查报告

### 技术特点

- **工程化架构**：模块化设计，清晰的代码组织与职责分离
- **设计模式**：采用工厂模式管理 LLM 实例，使用良好的类设计提升代码可维护性
- **灵活配置**：基于环境变量的配置管理，支持多环境部署
- **完善日志**：结构化日志系统，便于调试与问题追踪
- **可扩展性**：统一的工具接口，轻松集成新的数据源与分析能力

### 工程化实践

本项目在 LangGraph 官方教程基础上进行了大量工程化改造：

- **🏭 工厂模式**：`LLMFactory` 统一管理不同类型的 LLM 实例（带工具/不带工具），便于配置和复用
- **📦 模块化设计**：清晰的目录结构，工具、节点、分析器等组件各司其职
- **🎯 抽象基类**：`BaseTool` 定义统一的工具接口，新工具只需继承并实现核心方法
- **⚙️ 配置管理**：使用 dataclass 封装配置，类型安全且易于验证
- **📝 日志系统**：统一的日志管理，支持不同级别和输出方式
- **🧪 测试覆盖**：完善的单元测试，保证代码质量和稳定性

## 🏗️ 系统架构

### 工作流程图

```mermaid
graph TB
    Start([<b>👤 用户提问</b>])
    AI[<b>🤖 AI 分析判断</b>]
    Search[<b>🔍 搜索与信息收集</b><br/><i>Tavily Search</i>]
    Evidence[<b>📊 证据整理与分析</b>]
    Decision{<b>👤 人工决策点</b><br/><i>Interrupt</i>}
    MoreSearch[<b>🔄 继续搜索更多信息</b>]
    DeepVerify[<b>🌐 深度验证特定证据</b><br/><i>ZenRows Scraping</i>]
    Report[<b>📝 生成最终报告</b>]
    End([<b>✅ 结束</b>])

    Start --> AI
    AI --> Search
    Search --> Evidence
    Evidence --> Decision

    Decision -->|<b>继续搜索</b>| MoreSearch
    Decision -->|<b>深度验证</b>| DeepVerify
    Decision -->|<b>生成报告</b>| Report

    MoreSearch --> AI
    DeepVerify --> AI
    Report --> End

    style Start fill:#4A90E2,stroke:#2E5C8A,stroke-width:3px,color:#fff
    style AI fill:#F5A623,stroke:#C67E00,stroke-width:3px,color:#fff
    style Search fill:#7ED321,stroke:#5A9A16,stroke-width:3px,color:#fff
    style Evidence fill:#BD10E0,stroke:#8B0AA8,stroke-width:3px,color:#fff
    style Decision fill:#D0021B,stroke:#9A0115,stroke-width:4px,color:#fff
    style MoreSearch fill:#50E3C2,stroke:#3AB09E,stroke-width:3px,color:#000
    style DeepVerify fill:#4A90E2,stroke:#2E5C8A,stroke-width:3px,color:#fff
    style Report fill:#F8E71C,stroke:#BDB016,stroke-width:3px,color:#000
    style End fill:#7ED321,stroke:#5A9A16,stroke-width:3px,color:#fff

    linkStyle 0,1,2,3 stroke:#333,stroke-width:3px
    linkStyle 4,5,6 stroke:#D0021B,stroke-width:3px
    linkStyle 7,8 stroke:#4A90E2,stroke-width:3px,stroke-dasharray:5
    linkStyle 9 stroke:#7ED321,stroke-width:3px
```

### 核心组件

#### 1. 状态图编排 (LangGraph)
- **智能路由**：基于上下文动态决定执行流程
- **人机协同**：在关键节点引入人工审核机制
- **灵活扩展**：支持新增验证节点与决策逻辑

#### 2. 多源信息采集
- **Tavily 搜索**：快速获取网络信息，支持深度搜索模式
- **ZenRows 爬取**：智能解析网页内容，提取结构化数据
- **时间工具**：提供准确的时间上下文信息

#### 3. 智能分析引擎
- **证据评估**：自动分析搜索结果的相关性与可信度
- **深度验证**：针对关键信息进行多维度交叉验证
- **报告生成**：整合证据链，生成结构化核查报告

## 🚀 快速开始

### 环境要求

- **Python**: 3.12 或更高版本
- **操作系统**: Linux / macOS / Windows

### 安装步骤

#### 1. 克隆项目

```bash
git clone <repository-url>
cd websearch_chatbot
```

#### 2. 安装依赖

```bash
# 安装生产环境依赖
pip install -e .

# 如需开发环境（包含测试工具）
pip install -e ".[dev]"
```

#### 3. 配置环境变量

复制配置模板并填入 API 密钥：

```bash
cp .env.example .env
```

编辑 `.env` 文件，配置以下必需项：

```env
# LLM Configuration (通义千问)
DASHSCOPE_API_KEY=your_dashscope_api_key
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# Tavily Search Configuration
TAVILY_API_KEY=your_tavily_api_key

# ZenRows Web Scraping Configuration
ZENROWS_API_KEY=your_zenrows_api_key
```

### 运行项目

#### 交互式命令行模式

```bash
python main.py
```

在命令行中输入您想要验证的信息，系统将自动启动核查流程。

## 📋 配置说明

### 环境变量详解

| 变量名 | 说明 | 默认值 | 必填 |
|--------|------|--------|------|
| `DASHSCOPE_API_KEY` | 通义千问 API 密钥 | - | ✓ |
| `DASHSCOPE_BASE_URL` | 通义千问 API 端点 | - | ✓ |
| `LLM_MODEL` | 使用的 LLM 模型 | `qwen-plus-latest` | |
| `LLM_TEMPERATURE` | 生成温度参数 | `1.0` | |
| `LLM_MAX_TOKENS` | 最大 Token 数 | `65768` | |
| `TAVILY_API_KEY` | Tavily 搜索 API 密钥 | - | ✓ |
| `TAVILY_MAX_RESULTS` | 搜索结果数量 | `5` | |
| `TAVILY_SEARCH_DEPTH` | 搜索深度 | `basic` | |
| `ZENROWS_API_KEY` | ZenRows 爬取 API 密钥 | - | ✓ |
| `ZENROWS_TIMEOUT` | 爬取超时时间（秒） | `30` | |
| `ZENROWS_JS_RENDER` | 是否渲染 JavaScript | `false` | |
| `DEBUG` | 调试模式 | `false` | |
| `LOG_LEVEL` | 日志级别 | `INFO` | |

### API 密钥获取

- **通义千问 API**: [阿里云 DashScope](https://dashscope.aliyun.com/)
- **Tavily API**: [Tavily Search](https://tavily.com/)
- **ZenRows API**: [ZenRows](https://www.zenrows.com/)

## 🔧 开发指南

### 项目结构

```
websearch_chatbot/
├── agent/                      # 核心代理模块
│   ├── tools/                  # 工具集合
│   │   ├── base_tool.py       # 工具基类
│   │   ├── tavily_websearch_tool.py
│   │   ├── web_scraper_tool.py
│   │   └── time_tool.py
│   ├── analyzer/               # 分析引擎
│   │   └── deep_verifier.py   # 深度验证模块
│   ├── config.py              # 配置管理
│   ├── graph.py               # LangGraph 状态图
│   ├── nodes.py               # 节点定义
│   ├── state.py               # 状态定义
│   ├── prompt.py              # 提示词模板
│   └── logger.py              # 日志系统
├── tests/                     # 测试模块
├── main.py                    # 程序入口
├── pyproject.toml            # 项目配置
├── .env.example              # 环境变量模板
└── README.md
```

### 运行测试

```bash
# 运行所有测试
pytest

# 运行特定测试文件
pytest tests/test_config.py

# 查看测试覆盖率
pytest --cov=agent --cov-report=html
```

### 代码规范

```bash
# 代码格式化
black .

# 代码质量检查
ruff check .
```

## 🛠️ 扩展开发

### 二次开发建议

项目采用模块化架构，非常适合二次开发和功能扩展：

#### 1. 搭建 Web 前后端系统

- **后端集成**：将 `agent/graph.py` 中的状态图封装为 API 接口
- **前端开发**：基于现有的工作流构建可视化界面
- **流式输出**：利用 LangGraph 的流式能力实现实时反馈
- **会话管理**：扩展状态管理，支持多用户并发访问

#### 2. API 服务化

- **RESTful API**：封装核心功能为标准 REST 接口
- **异步处理**：利用 Python 异步特性提升并发性能
- **认证授权**：添加用户认证和权限管理
- **限流控制**：保护 API 密钥和服务稳定性

#### 3. 功能扩展方向

- **多语言支持**：扩展对不同语言的信息核查能力
- **自定义数据源**：集成更多搜索引擎和数据源
- **历史记录**：实现核查历史的存储和检索
- **协作功能**：支持团队协作的事实核查流程

### 添加自定义工具

1. 继承 `BaseTool` 基类创建新工具
2. 实现必需的抽象方法
3. 在状态图中注册新工具

详细示例请参考 `agent/tools/` 目录下的现有工具实现。

### 自定义验证流程

通过修改 `agent/graph.py` 中的状态图定义，可以自定义验证流程、添加新的决策节点或调整工作流逻辑。

## 📚 技术栈

- **LangGraph** - 状态图编排框架
- **LangChain** - LLM 应用开发框架
- **通义千问 (Qwen)** - 大语言模型
- **Tavily** - 网络搜索引擎
- **ZenRows** - 网页爬取与格式化
- **pytest** - 单元测试框架

## 🤝 贡献指南

我们欢迎所有形式的贡献！

1. Fork 本项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 提交 Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 👨‍💻 作者

- **Author**: Huang Suxiang
- **Email**: huangsuxiang5@gmail.com
- **Date**: 2025.10.20

## 🙏 致谢

本项目基于 [LangGraph 官方教程](https://langchain-ai.github.io/langgraph/) 开发，特别感谢 LangChain 社区的支持与贡献。

## 📮 联系方式

如有问题或建议，欢迎通过以下方式联系：

- 提交 [Issue](../../issues)
- 发送邮件至 huangsuxiang5@gmail.com

---

<div align="center">
Made with ❤️ by Huang Suxiang
</div>
