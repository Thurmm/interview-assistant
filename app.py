"""
面试模拟助手 - Flask后端 + 大模型驱动
"""
from flask import Flask, render_template, request, jsonify, session, send_file
import json
import os
import uuid
import re
import io
import struct
import base64
import hashlib
import hmac
import time
import numpy as np
from datetime import datetime
import requests

app = Flask(__name__)
app.secret_key = 'interview_assistant_secret_key_2024'
app.config['DATA_DIR'] = 'data'
app.config['CONVOS_FILE'] = 'data/conversations.json'
app.config['SETTINGS_FILE'] = 'data/settings.json'

os.makedirs(app.config['DATA_DIR'], exist_ok=True)

def load_json(filepath, default):
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    return default

def save_json(filepath, data):
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# ==================== 大模型调用 ====================

def call_llm(messages, model_config, temperature=0.7, max_tokens=2000):
    """调用大模型API"""
    api_type = model_config.get('type', 'openai')  # openai / claude / minimax / custom
    
    if api_type == 'openai':
        return call_openai(messages, model_config, temperature, max_tokens)
    elif api_type == 'claude':
        return call_claude(messages, model_config, temperature, max_tokens)
    elif api_type == 'minimax':
        return call_minimax(messages, model_config, temperature, max_tokens)
    elif api_type == 'custom':
        return call_custom(messages, model_config, temperature, max_tokens)
    else:
        return {"error": f"不支持的API类型: {api_type}"}

def call_openai(messages, config, temperature, max_tokens):
    """调用 OpenAI 兼容 API"""
    api_key = config.get('api_key', '')
    base_url = config.get('base_url', 'https://api.openai.com/v1')
    model = config.get('model', 'gpt-4')
    
    if not api_key:
        return {"error": "请先配置 API Key"}
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    
    try:
        resp = requests.post(f"{base_url.rstrip('/')}/chat/completions", 
                           headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return {"content": data['choices'][0]['message']['content']}
    except requests.exceptions.Timeout:
        return {"error": "API 请求超时，请检查网络或重试"}
    except requests.exceptions.RequestException as e:
        return {"error": f"API 请求失败: {str(e)}"}
    except Exception as e:
        return {"error": f"调用失败: {str(e)}"}

def call_claude(messages, config, temperature, max_tokens):
    """调用 Claude API"""
    api_key = config.get('api_key', '')
    model = config.get('model', 'claude-3-sonnet-20240229')
    
    if not api_key:
        return {"error": "请先配置 API Key"}
    
    # 将 messages 转换为 Anthropic 格式
    system = ""
    claude_messages = []
    for msg in messages:
        if msg.get('role') == 'system':
            system = msg.get('content', '')
        elif msg.get('role') == 'user':
            claude_messages.append({"role": "user", "content": msg.get('content', '')})
        elif msg.get('role') == 'assistant':
            claude_messages.append({"role": "assistant", "content": msg.get('content', '')})
    
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01"
    }
    
    payload = {
        "model": model,
        "messages": claude_messages,
        "system": system,
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    
    try:
        resp = requests.post("https://api.anthropic.com/v1/messages",
                           headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return {"content": data['content'][0]['text']}
    except Exception as e:
        return {"error": f"Claude API 调用失败: {str(e)}"}

def call_minimax(messages, config, temperature, max_tokens):
    """调用 MiniMax API (兼容 OpenAI 格式)"""
    api_key = config.get('api_key', '')
    base_url = config.get('base_url', 'https://api.minimax.chat/v1')
    model = config.get('model', 'abab6-chat')
    
    if not api_key:
        return {"error": "请先配置 API Key"}
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    
    try:
        resp = requests.post(f"{base_url.rstrip('/')}/chat/completions", 
                           headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return {"content": data['choices'][0]['message']['content']}
    except requests.exceptions.Timeout:
        return {"error": "API 请求超时，请检查网络或重试"}
    except requests.exceptions.RequestException as e:
        return {"error": f"API 请求失败: {str(e)}"}
    except Exception as e:
        return {"error": f"调用失败: {str(e)}"}

def call_custom(messages, config, temperature, max_tokens):
    """调用自定义 API (兼容其他模型)"""
    api_key = config.get('api_key', '')
    base_url = config.get('base_url', '')
    model = config.get('model', '')
    
    if not base_url or not model:
        return {"error": "请配置完整的 API 地址和模型名称"}
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}" if api_key else ""
    }
    
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    
    try:
        resp = requests.post(f"{base_url.rstrip('/')}/chat/completions",
                           headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return {"content": data['choices'][0]['message']['content']}
    except Exception as e:
        return {"error": f"API 调用失败: {str(e)}"}

# ==================== 面试逻辑 ====================

def generate_interview_question(convo_data, model_config):
    """根据上下文生成下一个面试问题"""
    position = convo_data.get('settings', {}).get('position', '软件工程师')
    company = convo_data.get('settings', {}).get('company', '')
    experience = convo_data.get('settings', {}).get('experience', '')
    question_count = convo_data.get('current_question_index', 0)
    
    # 构建对话历史摘要
    messages_history = ""
    for msg in convo_data.get('messages', []):
        if msg.get('role') == 'interviewer' and not msg.get('is_question'):
            continue
        if msg.get('is_question'):
            messages_history += f"面试官问: {msg.get('content', '')}\n"
        elif msg.get('role') == 'user':
            messages_history += f"应聘者答: {msg.get('content', '')}\n"
    
    prompt = f"""你是一位专业的面试官，正在为{company}面试{position}岗位的候选人。

已完成的问答：
{messages_history}

这是第{question_count + 1}道问题。

请根据候选人的背景和前面的回答，选择一个合适的面试问题。

要求：
1. 难度适中，符合{experience}经验要求
2. 问题要具体、有深度，能考察真实能力
3. 不要重复之前问过的问题
4. 如果面试已经充分，可以出一道总结性问题

直接输出问题内容，不要加前缀或解释。"""
    
    result = call_llm([
        {"role": "system", "content": "你是一位专业、友善的面试官。"},
        {"role": "user", "content": prompt}
    ], model_config, temperature=0.8, max_tokens=500)
    
    if result.get('error'):
        return None, result['error']
    
    # 清理输出，只保留问题本身
    content = result['content'].strip()
    # 移除可能的引号、前缀等
    content = content.strip('"\'')
    # 如果有"问题："这样的前缀也去掉
    if ':' in content and len(content) < 100:
        content = content.split(':', 1)[-1].strip()

    start = content.find('<think>')
    end = content.find('</think>', start)  # 从start开始查找
    if start != -1 and end != -1:
        content = content[:start] + content[end + len("</think>")+2:]  # 删除从'['到']'的部分（包括']'）

    return content, None

def evaluate_answer(question, answer, convo_data, model_config):
    """评估用户回答，给出分数和反馈"""
    if not answer or not answer.strip():
        return {
            "score": 0,
            "model_answer": "请提供一个有效的回答",
            "feedback": "未检测到有效回答"
        }
    
    position = convo_data.get('settings', {}).get('position', '软件工程师')
    experience = convo_data.get('settings', {}).get('experience', '')
    
    prompt = f"""你是一位专业的面试官，正在评估一位应聘{position}岗位（要求{experience}经验）的候选人的回答。

面试问题：{question}

候选人的回答：{answer}

请从以下几个维度评估回答：
1. 回答的完整性和相关性
2. 展现的专业能力和经验
3. 表达的逻辑性和清晰度
4. 回答的深度和洞察力

请用JSON格式回复，包含以下字段：
- score: 0-10的整数评分
- feedback: 简短的评价反馈（1-2句话）
- model_answer: 一个更好的回答范例（2-3句话）

只返回JSON，不要其他内容。"""
    
    result = call_llm([
        {"role": "system", "content": "你是一位专业的面试官评估专家。评估要客观公正。"},
        {"role": "user", "content": prompt}
    ], model_config, temperature=0.3, max_tokens=1000)
    
    if result.get('error'):
        return {
            "score": 5,
            "model_answer": f"作为{position}，建议从实际项目经验出发，结合具体案例来回答会更好。",
            "feedback": "回答已记录"
        }
    
    # 解析JSON响应
    try:
        content = result['content']
        # 提取JSON
        json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
        if json_match:
            evaluation = json.loads(json_match.group())
        else:
            evaluation = json.loads(content.strip())
        
        return {
            "score": max(0, min(10, int(evaluation.get('score', 5)))),
            "model_answer": evaluation.get('model_answer', '').strip(),
            "feedback": evaluation.get('feedback', '').strip()
        }
    except json.JSONDecodeError:
        return {
            "score": 5,
            "model_answer": "建议从实际项目经验出发，结合具体案例来回答。",
            "feedback": "回答已记录"
        }

def should_end_interview(convo_data, model_config):
    """判断面试是否应该结束"""
    question_count = convo_data.get('current_question_index', 0)
    
    # 基础限制：最多10个问题
    if question_count >= 10:
        return True
    
    # 让模型判断
    messages_history = ""
    for msg in convo_data.get('messages', []):
        if msg.get('is_question'):
            messages_history += f"Q{question_count}: {msg.get('content', '')}\n"
        elif msg.get('role') == 'user':
            messages_history += f"回答: {msg.get('content', '')[:100]}...\n"
    
    prompt = f"""这是一个{position}岗位的面试，目前问了{question_count}个问题。

面试摘要：
{messages_history}

基于这个对话，你觉得面试是否已经充分评估了候选人？
- 如果已经问了足够多的问题（有深度的问题，覆盖了关键能力）
- 或者候选人表现明显不符合要求

请回答"结束"或"继续"，不要加其他内容。"""
    
    result = call_llm([
        {"role": "system", "content": "你是一位专业的面试官。"},
        {"role": "user", "content": prompt}
    ], model_config, temperature=0.1, max_tokens=50)
    
    content = result.get('content', '').strip().lower()
    return '结束' in content

def generate_closing_message(convo_data, model_config):
    """生成面试结束语"""
    position = convo_data.get('settings', {}).get('position', '')
    company = convo_data.get('settings', {}).get('company', '')
    
    prompt = f"""作为{company}的面试官，请为一位应聘{position}岗位的面试生成一段简短的结束语。

要求：
1. 感谢候选人的参与
2. 告知面试结束
3. 说明后续流程
4. 保持专业和友善

直接输出结束语，不要加前缀。"""
    
    result = call_llm([
        {"role": "system", "content": "你是一位专业、友善的面试官。"},
        {"role": "user", "content": prompt}
    ], model_config, temperature=0.7, max_tokens=300)
    
    return result.get('content', '非常感谢你的参与，今天的面试到此结束。我们会在一周内通知你结果。祝你好运！').strip()

# ==================== 路由 ====================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/history')
def history():
    return render_template('history.html')

@app.route('/settings')
def settings_page():
    return render_template('settings.html')

@app.route('/api/settings', methods=['GET', 'POST'])
def api_settings():
    if request.method == 'GET':
        settings = load_json(app.config['SETTINGS_FILE'], {
            "position": "Python开发工程师",
            "experience": "3年",
            "company": "某知名互联网公司",
            "interviewer_name": "面试官小智",
            "interview_type": "技术面试",
            "model_config": {
                "type": "openai",
                "api_key": "",
                "base_url": "https://api.openai.com/v1",
                "model": "gpt-4"
            }
        })
        return jsonify(settings)
    else:
        data = request.json
        save_json(app.config['SETTINGS_FILE'], data)
        return jsonify({"status": "ok", "message": "设置已保存"})

@app.route('/api/model/test', methods=['POST'])
def api_test_model():
    """测试模型连接"""
    config = request.json.get('model_config', {})
    
    result = call_llm([
        {"role": "user", "content": "请回复'连接成功'，只需要这三个字。"}
    ], config, temperature=0, max_tokens=100)
    
    if result.get('error'):
        return jsonify({"status": "error", "message": result['error']})
    
    content = result.get('content', '').strip()
    if '成功' in content or 'success' in content.lower():
        return jsonify({"status": "ok", "message": "连接成功！"})
    else:
        return jsonify({"status": "warning", "message": f"连接正常，但返回内容异常: {content[:50]}"})

@app.route('/api/conversations', methods=['GET'])
def api_conversations():
    convos = load_json(app.config['CONVOS_FILE'], [])
    return jsonify(convos)

@app.route('/api/conversation/<convo_id>', methods=['GET'])
def api_conversation(convo_id):
    convos = load_json(app.config['CONVOS_FILE'], [])
    for convo in convos:
        if convo.get('id') == convo_id:
            return jsonify(convo)
    return jsonify({"error": "对话不存在"}), 404

@app.route('/api/conversation/start', methods=['POST'])
def api_start_conversation():
    data = request.json or {}
    settings = load_json(app.config['SETTINGS_FILE'], {})
    model_config = settings.get('model_config', {})
    
    convo_id = str(uuid.uuid4())[:8]
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # 检查是否配置了API
    if not model_config.get('api_key'):
        return jsonify({
            "error": "请先在设置中配置大模型API",
            "need_config": True
        }), 400
    
    interviewer_name = settings.get('interviewer_name', '面试官')
    company = settings.get('company', '')
    position = settings.get('position', '')
    
    # 欢迎消息
    welcome = f"你好，欢迎来到{company}！我是{interviewer_name}，今天我们将进行{position}岗位的面试。准备好了吗？我们开始吧。"
    
    new_convo = {
        "id": convo_id,
        "created_at": now,
        "updated_at": now,
        "settings": settings,
        "messages": [
            {"role": "interviewer", "content": welcome, "timestamp": now}
        ],
        "current_question_index": 0,
        "status": "in_progress"
    }
    
    convos = load_json(app.config['CONVOS_FILE'], [])
    convos.insert(0, new_convo)
    save_json(app.config['CONVOS_FILE'], convos)
    
    # 生成第一个问题
    question, error = generate_interview_question(new_convo, model_config)
    
    if error:
        return jsonify({
            "error": f"生成问题失败: {error}",
            "convo": new_convo
        })
    
    # 更新对话，添加第一个问题
    now2 = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_convo['messages'].append({
        "role": "interviewer",
        "content": question,
        "timestamp": now2,
        "is_question": True
    })
    new_convo['current_question_index'] = 1
    new_convo['updated_at'] = now2
    
    convos = load_json(app.config['CONVOS_FILE'], [])
    for i, c in enumerate(convos):
        if c['id'] == convo_id:
            convos[i] = new_convo
            break
    save_json(app.config['CONVOS_FILE'], convos)
    
    return jsonify({
        "convo_id": convo_id,
        "welcome": welcome,
        "first_question": question,
        "convo": new_convo
    })

@app.route('/api/conversation/<convo_id>/answer', methods=['POST'])
def api_answer(convo_id):
    data = request.json
    user_answer = data.get('answer', '')
    
    convos = load_json(app.config['CONVOS_FILE'], [])
    convo = None
    convo_idx = None
    
    for i, c in enumerate(convos):
        if c.get('id') == convo_id:
            convo = c
            convo_idx = i
            break
    
    if not convo:
        return jsonify({"error": "对话不存在"}), 404
    
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    model_config = convo.get('settings', {}).get('model_config', {})
    
    # 获取当前问题
    current_question = ""
    for msg in reversed(convo['messages']):
        if msg.get('is_question'):
            current_question = msg.get('content', '')
            break
    
    # 评估回答
    evaluation = evaluate_answer(current_question, user_answer, convo, model_config)
    
    # 添加用户回答
    convo['messages'].append({
        "role": "user",
        "content": user_answer,
        "timestamp": now,
        "score": evaluation['score'],
        "model_answer": evaluation['model_answer'],
        "feedback": evaluation['feedback']
    })
    
    # 检查是否结束面试
    should_end = should_end_interview(convo, model_config) if convo.get('current_question_index', 0) >= 3 else False
    
    if should_end:
        closing = generate_closing_message(convo, model_config)
        convo['messages'].append({
            "role": "interviewer",
            "content": closing,
            "timestamp": now
        })
        convo['status'] = 'completed'
    else:
        # 生成下一个问题
        question, error = generate_interview_question(convo, model_config)
        
        if error:
            closing = f"面试过程中遇到一些问题: {error}"
            convo['messages'].append({
                "role": "interviewer",
                "content": closing,
                "timestamp": now
            })
            convo['status'] = 'completed'
        else:
            convo['messages'].append({
                "role": "interviewer",
                "content": question,
                "timestamp": now,
                "is_question": True
            })
            convo['current_question_index'] = convo.get('current_question_index', 0) + 1
    
    convo['updated_at'] = now
    
    convos[convo_idx] = convo
    save_json(app.config['CONVOS_FILE'], convos)
    
    # 找到下一个问题
    next_question = None
    if convo['status'] != 'completed':
        for msg in reversed(convo['messages']):
            if msg.get('is_question') and msg.get('timestamp') != now:
                next_question = msg.get('content', '')
                break
    
    return jsonify({
        "evaluation": evaluation,
        "next_question": next_question,
        "is_finished": convo['status'] == 'completed',
        "messages": convo['messages']
    })

@app.route('/api/conversation/<convo_id>/delete', methods=['DELETE'])
def api_delete_conversation(convo_id):
    convos = load_json(app.config['CONVOS_FILE'], [])
    convos = [c for c in convos if c.get('id') != convo_id]
    save_json(app.config['CONVOS_FILE'], convos)
    return jsonify({"status": "ok"})

@app.route('/api/conversation/<convo_id>/report', methods=['GET'])
def api_generate_report(convo_id):
    """生成面试总结报告"""
    convos = load_json(app.config['CONVOS_FILE'], [])
    convo = None
    for c in convos:
        if c.get('id') == convo_id:
            convo = c
            break
    
    if not convo:
        return jsonify({"error": "面试记录不存在"}), 404
    
    # 收集用户回答及评估
    user_messages = [m for m in convo.get('messages', []) if m.get('role') == 'user']
    
    # 计算统计数据
    total_questions = len(user_messages)
    if total_questions == 0:
        return jsonify({"error": "暂无回答数据，无法生成报告"}), 400
    
    scores = [m.get('score', 0) for m in user_messages if m.get('score') is not None]
    avg_score = sum(scores) / len(scores) if scores else 0
    
    # 按分数分类问题
    low_score_msgs = [m for m in user_messages if m.get('score', 0) < 4]
    mid_score_msgs = [m for m in user_messages if 4 <= m.get('score', 0) < 7]
    high_score_msgs = [m for m in user_messages if m.get('score', 0) >= 7]
    
    # 生成报告内容
    report_lines = [
        f"# {convo.get('settings', {}).get('position', '面试')} - 面试总结报告",
        "",
        f"**公司**: {convo.get('settings', {}).get('company', '未知')}",
        f"**职位**: {convo.get('settings', {}).get('position', '未知')}",
        f"**面试时间**: {convo.get('created_at', '-')}",
        f"**面试状态**: {'已完成' if convo.get('status') == 'completed' else '已停止' if convo.get('status') == 'stopped' else '进行中'}",
        "",
        "---",
        "",
        "## 📊 面试概况",
        "",
        f"- 总问题数: **{total_questions}** 道",
        f"- 最高分: **{max(scores) if scores else '-'}** /10",
        f"- 最低分: **{min(scores) if scores else '-'}** /10",
        f"- 平均分: **{avg_score:.1f}** /10",
        "",
    ]
    
    # 详细问答记录
    report_lines += [
        "---",
        "",
        "## 📝 问答详情",
        ""
    ]
    
    interviewer_msgs = [m for m in convo.get('messages', []) if m.get('role') == 'interviewer']
    qa_pairs = []
    for msg in convo.get('messages', []):
        if msg.get('role') == 'interviewer' and msg.get('is_question'):
            qa_pairs.append({"question": msg.get('content', ''), "answer": None, "feedback": None, "score": None, "model_answer": None})
        elif msg.get('role') == 'user' and qa_pairs:
            qa_pairs[-1]["answer"] = msg.get('content', '')
            qa_pairs[-1]["score"] = msg.get('score')
            qa_pairs[-1]["feedback"] = msg.get('feedback', '')
            qa_pairs[-1]["model_answer"] = msg.get('model_answer', '')
    
    for i, qa in enumerate(qa_pairs, 1):
        score = qa["score"]
        score_str = f"{score}/10" if score is not None else "未评分"
        score_emoji = "🟢" if (score or 0) >= 7 else "🟡" if (score or 0) >= 4 else "🔴"
        
        report_lines.append(f"### {score_emoji} 第{i}题 (得分: {score_str})")
        report_lines.append("")
        report_lines.append(f"**面试官提问**: {qa['question']}")
        report_lines.append("")
        report_lines.append(f"**你的回答**: {qa['answer'] or '未回答'}")
        report_lines.append("")
        if qa['feedback']:
            report_lines.append(f"**💡 点评**: {qa['feedback']}")
            report_lines.append("")
        if qa['model_answer']:
            report_lines.append(f"**✨ 参考回答**: {qa['model_answer']}")
            report_lines.append("")
        report_lines.append("---")
        report_lines.append("")
    
    # 需要强化的地方
    if low_score_msgs:
        report_lines += [
            "## 🔴 需要重点强化",
            ""
        ]
        for qa in qa_pairs:
            if qa["score"] is not None and qa["score"] < 4:
                report_lines.append(f"- **{qa['question'][:50]}...**")
                if qa['model_answer']:
                    report_lines.append(f"  - 参考: {qa['model_answer'][:100]}...")
                report_lines.append("")
    
    if mid_score_msgs:
        report_lines += [
            "## 🟡 可进一步提升",
            ""
        ]
        for qa in qa_pairs:
            if qa["score"] is not None and 4 <= qa["score"] < 7:
                report_lines.append(f"- **{qa['question'][:50]}...**")
                if qa['model_answer']:
                    report_lines.append(f"  - 参考: {qa['model_answer'][:100]}...")
                report_lines.append("")
    
    if high_score_msgs:
        report_lines += [
            "## 🟢 掌握良好",
            ""
        ]
        for qa in qa_pairs:
            if qa["score"] is not None and qa["score"] >= 7:
                report_lines.append(f"- {qa['question'][:60]}")
        report_lines.append("")
    
    # 总体建议
    report_lines += [
        "---",
        "",
        "## 💪 总体建议",
        ""
    ]
    
    if avg_score >= 7:
        report_lines.append("本次面试表现良好，继续保持！建议针对中等分数的问题进行针对性练习。")
    elif avg_score >= 4:
        report_lines.append("面试表现中等，建议系统复习相关知识点，重点突破弱项。多做模拟练习。")
    else:
        report_lines.append("面试基础需要加强，建议先系统学习岗位相关知识，多做练习后再尝试面试。")
    
    report_lines.append("")
    report_lines.append(f"*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
    
    report_content = "\n".join(report_lines)
    
    # 返回文件下载
    filename = f"面试报告_{convo.get('settings', {}).get('company', '未知')}_{convo.get('created_at', '')[:10]}.md"
    return send_file(
        io.BytesIO(report_content.encode('utf-8')),
        mimetype='text/markdown',
        as_attachment=True,
        download_name=filename
    )


@app.route('/api/conversation/<convo_id>/stop', methods=['POST'])
def api_stop_conversation(convo_id):
    """主动停止面试"""
    data = request.json
    
    convos = load_json(app.config['CONVOS_FILE'], [])
    for i, c in enumerate(convos):
        if c.get('id') == convo_id:
            convos[i]['messages'] = data.get('messages', c['messages'])
            convos[i]['status'] = data.get('status', 'stopped')
            convos[i]['updated_at'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            save_json(app.config['CONVOS_FILE'], convos)
            return jsonify({"status": "ok"})
    
    return jsonify({"error": "对话不存在"}), 404


# 语音识别缓存
voice_token_cache = {}

@app.route('/api/voice/test', methods=['POST'])
def api_voice_test():
    """测试语音配置"""
    data = request.json
    provider = data.get('provider', 'baidu')
    
    if provider == 'baidu':
        app_id = data.get('app_id')
        api_key = data.get('api_key')
        secret_key = data.get('secret_key')
        
        if not all([app_id, api_key, secret_key]):
            return jsonify({"status": "error", "message": "配置不完整"})
        
        try:
            token_url = f"https://aip.baidubce.com/oauth/2.0/token?grant_type=client_credentials&client_id={api_key}&client_secret={secret_key}"
            resp = requests.get(token_url, timeout=10)
            result = resp.json()
            
            if 'access_token' in result:
                voice_token_cache['baidu'] = {
                    'app_id': app_id,
                    'api_key': api_key,
                    'secret_key': secret_key,
                    'access_token': result['access_token'],
                    'expires_at': datetime.now().timestamp() + result.get('expires_in', 0)
                }
                return jsonify({"status": "ok", "message": "配置正确"})
            else:
                return jsonify({"status": "error", "message": result.get('error_description', '认证失败')})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)})
    
    elif provider == 'xfyun':
        app_id = data.get('app_id')
        api_key = data.get('api_key')
        api_secret = data.get('api_secret')
        
        if not all([app_id, api_key, api_secret]):
            return jsonify({"status": "error", "message": "配置不完整"})
        
        try:
            # 讯飞鉴权：生成authorization签名
            ts = str(int(time.time()))
            sign_str = f"{api_key}{ts}"
            sign = hashlib.sha256(sign_str.encode()).digest()
            sign_b64 = base64.b64encode(sign).decode()
            
            # 保存到缓存
            voice_token_cache['xfyun'] = {
                'app_id': app_id,
                'api_key': api_key,
                'api_secret': api_secret,
                'ts': ts,
                'sign': sign_b64
            }
            return jsonify({"status": "ok", "message": "配置正确"})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)})
    
    return jsonify({"status": "error", "message": "未知服务商"})

@app.route('/api/voice/recognize', methods=['POST'])
def api_voice_recognize():
    """语音识别"""
    settings = load_json(app.config['SETTINGS_FILE'], {})
    provider = settings.get('voice_provider', 'baidu')
    
    if provider == 'baidu':
        return recognize_baidu(settings)
    elif provider == 'xfyun':
        return recognize_xfyun(settings)
    else:
        return jsonify({"error": "未配置语音识别"}), 400

def recognize_baidu(settings):
    """百度语音识别"""
    voice_config = settings.get('baidu_voice', {})
    if not all([voice_config.get('app_id'), voice_config.get('api_key'), voice_config.get('secret_key')]):
        return jsonify({"error": "请先在设置中配置百度语音识别"}), 400
    
    if 'audio' not in request.files:
        return jsonify({"error": "没有音频文件"})
    
    audio_file = request.files['audio']
    audio_data = audio_file.read()
    
    cached = voice_token_cache.get('baidu', {})
    now = datetime.now().timestamp()
    
    if cached.get('expires_at', 0) > now:
        access_token = cached['access_token']
    else:
        token_url = f"https://aip.baidubce.com/oauth/2.0/token?grant_type=client_credentials&client_id={voice_config['api_key']}&client_secret={voice_config['secret_key']}"
        try:
            resp = requests.get(token_url, timeout=10)
            result = resp.json()
            if 'access_token' not in result:
                return jsonify({"error": "获取access_token失败"})
            access_token = result['access_token']
            cached['access_token'] = access_token
            cached['expires_at'] = now + result.get('expires_in', 0)
        except Exception as e:
            return jsonify({"error": f"请求失败: {str(e)}"})
    
    try:
        audio_base64 = base64.b64encode(audio_data).decode('utf-8')
        
        payload = {
            "format": "webm",
            "rate": 16000,
            "dev_pid": 1537,
            "cuid": "interview_assistant",
            "len": len(audio_data),
            "channel": 1,
            "token": access_token,
            "speech": audio_base64
        }
        
        resp = requests.post("https://vop.baidu.com/server_api", 
                           json=payload, headers={"Content-Type": "application/json"}, timeout=10)
        result = resp.json()
        
        if result.get('err_no') == 0:
            return jsonify({"text": result.get('result', [''])[0]})
        else:
            return jsonify({"error": f"识别失败: {result.get('err_msg', '未知错误')}"})
    except Exception as e:
        return jsonify({"error": f"识别请求失败: {str(e)}"})
def recognize_xfyun(settings):
    """讯飞语音识别 - WebSocket接口"""
    import websocket
    import datetime
    import threading
    import time
    import json
    
    voice_config = settings.get('xfyun_voice', {})
    if not all([voice_config.get('app_id'), voice_config.get('api_key'), voice_config.get('api_secret')]):
        return jsonify({"error": "请先在设置中配置讯飞语音识别"}), 400
    
    if 'audio' not in request.files:
        return jsonify({"error": "没有音频文件"})
    
    audio_file = request.files['audio']
    audio_data = audio_file.read()
    
    if len(audio_data) < 1000:
        return jsonify({"error": "音频数据太短"}), 400
    
    app_id = voice_config['app_id']
    api_key = voice_config['api_key']
    api_secret = voice_config['api_secret']
    host = 'iat.xf-yun.com'
    
    # RFC1123时间
    now = datetime.datetime.utcnow()
    date_str = now.strftime('%a, %d %b %Y %H:%M:%S GMT')
    
    # 签名
    signature_origin = f"host: {host}\ndate: {date_str}\nGET /v1 HTTP/1.1"
    signature_sha = hmac.new(api_secret.encode('utf-8'), signature_origin.encode('utf-8'), hashlib.sha256).digest()
    signature_b64 = base64.b64encode(signature_sha).decode('utf-8')
    authorization_origin = f'api_key="{api_key}", algorithm="hmac-sha256", headers="host date request-line", signature="{signature_b64}"'
    authorization = base64.b64encode(authorization_origin.encode('utf-8')).decode('utf-8')
    
    ws_url = f"wss://{host}/v1?authorization={authorization}&date={date_str.replace(' ', '%20')}&host={host}"
    
    result_text = [""]
    error_result = [None]
    
    def on_message(ws, message):
        try:
            data = json.loads(message)
            code = data.get('header', {}).get('code', 1)
            if code != 0:
                error_result[0] = f"识别错误: {data.get('header', {}).get('message', '未知')}"
                ws.close()
                return
            
            payload = data.get('payload', {})
            result_data = payload.get('result', {})
            text_data = result_data.get('text', '')
            
            if text_data:
                decoded = base64.b64decode(text_data).decode('utf-8')
                text_obj = json.loads(decoded)
                for ws_item in text_obj.get('ws', []):
                    for cw in ws_item.get('cw', []):
                        result_text[0] += cw.get('w', '')
            
            if data.get('header', {}).get('status') == 2:
                ws.close()
        except Exception as e:
            error_result[0] = f"解析错误: {str(e)}"
            ws.close()
    
    def on_error(ws, error):
        error_result[0] = f"WebSocket错误: {str(error)}"
    
    def on_close(ws, code, msg):
        pass
    
    def on_open(ws):
        # 提取PCM数据
        if audio_data[:4] == b'RIFF':
            pos = audio_data.find(b'data')
            pcm = audio_data[pos+8:] if pos > 0 else audio_data[44:]
        else:
            pcm = audio_data
        
        # 分包发送
        chunk_size = 1280
        total = len(pcm)
        sent = 0
        seq = 0
        
        while sent < total:
            chunk = pcm[sent:sent+chunk_size]
            end = (sent + chunk_size >= total)
            status = 0 if seq == 0 else (2 if end else 1)
            
            frame = {
                "header": {"app_id": app_id, "status": status},
                "parameter": {"iat": {"domain": "slm", "language": "zh_cn", "accent": "mandarin", "result": {"encoding": "utf8"}}} if seq == 0 else {},
                "payload": {"audio": {"encoding": "raw", "sample_rate": 16000, "channels": 1, "bit_depth": 16, "status": status, "audio": base64.b64encode(chunk).decode('utf-8')}}
            }
            ws.send(json.dumps(frame))
            sent += len(chunk)
            seq += 1
            time.sleep(0.04)
    
    try:
        ws = websocket.WebSocketApp(ws_url, on_message=on_message, on_error=on_error, on_close=on_close)
        ws.on_open = on_open
        t = threading.Thread(target=ws.run_forever)
        t.daemon = True
        t.start()
        t.join(timeout=30)
        
        if error_result[0]:
            return jsonify({"error": error_result[0]})
        return jsonify({"text": result_text[0]})
    except Exception as e:
        return jsonify({"error": f"识别失败: {str(e)}"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)


