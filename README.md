# 🎯 面试模拟助手

AI 驱动的面试模拟工具，支持语音输入、实时评分、个性化反馈，帮助你高效备战面试。

## ✨ 功能特性

- **AI 动态出题** — 基于岗位信息动态生成面试问题
- **语音输入** — 支持百度、讯飞语音识别，点击 🎤 说话即可答题
- **实时评分** — 每道题回答后立即打分（0-10），附详细点评和参考回答
- **历史记录** — 保存每次面试记录，随时回顾复盘
- **报告导出** — 一键生成 Markdown 格式面试报告，分类总结强弱项
- **多模型支持** — OpenAI / Claude / MiniMax / 自定义 API 灵活切换

## 🚀 快速启动

### 1. 克隆项目

```bash
git clone https://github.com/Thurmm/interview-assistant.git
cd interview-assistant
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置

在 **面试设置** 页面配置：
- **大模型 API**：填入你的 API Key，选择模型（支持 OpenAI / Claude / MiniMax / 自定义）
- **语音识别**：填入百度或讯飞的 App ID 和密钥（可选，不配置也能用文字输入）

### 4. 运行

```bash
python app.py
```

然后打开 http://localhost:5000

## 📁 项目结构

```
interview_assistant/
├── app.py              # Flask 后端
├── audio_convert.py    # 音频格式转换工具
├── requirements.txt    # Python 依赖
├── data/               # 对话数据存储（自动创建）
├── static/
│   └── style.css       # 样式
└── templates/
    ├── index.html      # 面试对话页面
    ├── history.html    # 历史记录页面
    └── settings.html   # 设置页面
```

## 🛠️ 技术栈

- **后端**：Flask + Python 3
- **前端**：原生 HTML/CSS/JavaScript，无框架依赖
- **语音识别**：百度语音 API / 讯飞 WebSocket API
- **AI 模型**：OpenAI GPT / Claude / MiniMax 海螺

## 📝 面试报告示例

点击「生成报告」可导出包含以下内容的 Markdown 文件：

- 面试概况（总分、平均分、最高/最低分）
- 每道题的你的回答 + 点评 + 参考回答
- 🔴 需要重点强化的问题
- 🟡 可进一步提升的问题
- 🟢 掌握良好的问题
- 总体改进建议

## ⚠️ 注意事项

- 语音识别为可选功能，不配置不影响文字输入
- 对话数据保存在本地 `data/conversations.json`，定期备份
- 请勿将包含 API Key 的代码提交到公开仓库
