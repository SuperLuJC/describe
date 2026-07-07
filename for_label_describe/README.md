# LVLM 数据增强流水线 — 无人机图像视觉定位

## 概述

本流水线利用大视觉语言模型（LVLM）对已有的无人机图像 bbox 标注数据进行增强，自动生成 ODVG (Object-Directed Visual Grounding) 格式的结构化描述数据。

每条数据经过 5 个步骤处理：

- **主体方位**：基于九宫格的像素位置判定（纯规则，不调模型）
- **主体描述**：LVLM 对红色 bbox 目标生成细粒度描述 + 结构化属性
- **客体描述**：逐一遍历蓝色 bbox 目标，各自独立描述
- **空间关系**：边缘范围比较法判定方向 + LVLM 兜底 + 方向冲突检测
- **最终句子**：组合所有信息生成自然语言 caption

**模型层级**：主模型 qwen-vl-plus，高级回落模型 qwen3-vl-plus（仅当属性含 "unknown" 时触发）。

---

## 目录结构

```
for_label_describe/
├── README.md
├── PIPELINE_FLOW.md              # 完整流程文档（判断逻辑、判据决策树）
├── config.yml                    # 中心配置文件
├── analyze_stats.py              # 统计报告分析脚本
├── code/                         # Python 源码
│   ├── main.py                   # CLI 入口
│   ├── config_loader.py          # YAML 配置加载、环境变量替换、校验
│   ├── logger_setup.py           # 双通道日志（文件 + 控制台）
│   ├── pipeline.py               # 核心编排器
│   ├── data_loader.py            # JSONL 四文件管理（含 unknown）
│   ├── step_tracker.py           # 步骤状态追踪 + 回滚
│   ├── spatial_analyzer.py       # 空间分析（九宫格、边缘范围比较、方向判定）
│   ├── image_processor.py        # PIL bbox 绘制
│   ├── prompt_manager.py         # 提示词模板加载与渲染
│   ├── json_parser.py            # LVLM 响应 JSON 提取（容错）
│   ├── pipeline_stats.py         # 运行时统计收集
│   └── models/                   # 模型抽象层
│       ├── base.py               # BaseLVLMClient 抽象基类
│       ├── qwen_client.py        # 千问系列客户端
│       ├── openai_client.py      # GPT-4o 客户端
│       └── model_factory.py      # 工厂函数
├── visualize/                    # 可视化模块
│   ├── draw_annotations.py       # 标注可视化脚本
│   └── outputs/                  # 可视化输出目录
├── templates/                    # 输入输出格式模板
│   ├── input_has_obj.json
│   ├── input_no_obj.json
│   ├── output_has_obj.json
│   └── output_no_obj.json
├── prompts/                      # 英文提示词
│   ├── subject_description.txt
│   ├── object_description.txt
│   ├── spatial_relation.txt
│   ├── final_sentence.txt
│   └── final_sentence_no_obj.txt
├── prompts/chinese/              # 中文提示词
│   ├── subject_description.txt
│   ├── object_description.txt
│   ├── spatial_relation.txt
│   ├── final_sentence.txt
│   └── final_sentence_no_obj.txt
├── data/
│   └── test.jsonl                # 输入标注文件
├── output/
│   ├── annotated_images/         # 临时 bbox 标注图
│   └── results/
│       ├── <dataset>_working.jsonl
│       ├── <dataset>_completed.jsonl
│       ├── <dataset>_unknown.jsonl    # 高级模型也无法识别的条目
│       ├── <dataset>_error.jsonl
│       └── <dataset>_step_states.jsonl
└── logs/
    ├── pipeline_<ts>.log          # 运行日志
    ├── pipeline_detail_<ts>.log   # 详细步骤日志
    └── pipeline_stats_<ts>.json   # 统计报告
```

---

## 各文件作用详解

### 核心模块

| 文件 | 作用 |
|------|------|
| `code/main.py` | CLI 入口。支持 `--config`、`--rollback`、`--validate` 等参数。 |
| `code/pipeline.py` | 核心编排器。遍历数据、按序执行 5 步骤、速率控制、异常处理、ODVG 组装。 |
| `code/config_loader.py` | YAML 配置加载，`${ENV_VAR}` 替换，相对路径→绝对路径，必填校验。 |

### 数据与状态管理

| 文件 | 作用 |
|------|------|
| `code/data_loader.py` | **四文件管理**：working / completed / unknown / error。首次运行从输入复制，处理后分流。 |
| `code/step_tracker.py` | 每条数据每个步骤的状态持久化，支持步骤级和客体级回滚。 |

### 分析处理

| 文件 | 作用 |
|------|------|
| `code/spatial_analyzer.py` | **空间分析核心**。九宫格位置、IoU、**边缘范围比较法**（extent-based）方向判定、自然语言关系短语生成。 |
| `code/image_processor.py` | PIL 绘制 bbox（主体红/客体蓝），生成临时标注图。 |
| `code/json_parser.py` | 从 LVLM 响应中提取 JSON（处理 markdown 围栏、前后文本、嵌套花括号）。 |
| `code/pipeline_stats.py` | 运行时统计收集器，记录每次运行的完整指标，输出 JSON 报告。 |

### 模型层

| 文件 | 作用 |
|------|------|
| `code/models/base.py` | `BaseLVLMClient` 抽象基类 |
| `code/models/qwen_client.py` | 千问系列（DashScope OpenAI 兼容 API），base64 图片编码，指数退避重试 |
| `code/models/openai_client.py` | GPT-4o（openai SDK，惰性导入） |
| `code/models/model_factory.py` | 根据 `model.provider` 动态创建客户端 |

### 可视化

| 文件 | 作用 |
|------|------|
| `visualize/draw_annotations.py` | 读取 completed JSONL，生成带信息栏的标注可视化图 |

### 工具

| 文件 | 作用 |
|------|------|
| `analyze_stats.py` | 离线分析统计报告，支持单次详情和多次对比 |

---

## 数据处理流程

```
输入 JSONL → 复制到 _working.jsonl
    │
    ▼
逐条处理：
    │
    ├─ Step 1: subject_position      规则：九宫格，不调模型
    ├─ Step 2: subject_description   LVLM 返回 {phrase, attributes}
    │            └─ 有 unknown → 高级模型 qwen3-vl-plus 重试
    ├─ Step 3: object_descriptions   逐客体 LVLM，返回 [{phrase, attributes}]
    │            └─ 有 unknown → 高级模型逐客体重试
    ├─ Step 4: spatial_relations     边缘范围比较法 → certain/uncertain
    │            ├─ certain → 规则直接产出 {relation, method: "rule"}
    │            ├─ uncertain → LVLM 兜底 → {relation, method: "lvlm"}
    │            └─ 方向冲突检测 → LVLM 重判
    └─ Step 5: final_sentence        组合信息，LVLM 生成 caption
    │
    ▼
组装 ODVG 输出
    │
    ├─ 正常完成              → _completed.jsonl
    ├─ 属性仍有 unknown      → _unknown.jsonl
    └─ 异常崩溃              → _error.jsonl
```

### 输出格式 (ODVG v2.0.0)

```json
{
  "caption": "In the top-left of the image, a yellow and white bus is parked, with a white car located below it.",
  "image": {"filename": "2291_9999938_00000_d_0000036.jpg", "width": 1400, "height": 788},
  "subject": {
    "bbox": [56.6, 207.7, 214.0, 264.4],
    "phrase": "a yellow and white bus",
    "attributes": {"color": "yellow", "size": "large", "type": "bus", "category": "vehicle"},
    "global_position": "top-left"
  },
  "objects": [{
    "bbox": [113.8, 264.1, 180.2, 285.1],
    "phrase": "a white car with a blue roof",
    "attributes": {"color": "white", "size": "small", "type": "car", "category": "vehicle"},
    "spatial_relation": {"relation": "below", "method": "rule"}
  }],
  "pipeline_metadata": {
    "pipeline_version": "2.0.0",
    "output_format": "odvg",
    "model": "qwen-vl-plus",
    "completed_at": "2026-07-05T13:53:06",
    "steps_completed": ["subject_position", "subject_description", "object_descriptions", "spatial_relations", "final_sentence"]
  }
}
```

无客体时 `objects: []`。

---

## 空间关系判定逻辑

### 主方法：边缘范围比较法（Extent-based）

比较两个 bbox 的四条边缘在 X/Y 轴上的位置关系：

**X 轴**：`O.right ≤ S.left + tol → left` / `O.left ≥ S.right - tol → right` / 否则 → overlap
**Y 轴**：`O.bottom ≤ S.top + tol → above` / `O.top ≥ S.bottom - tol → below` / 否则 → overlap

> 图像坐标系：原点 (0,0) 在左上角，Y 向下增大。above = 更小的 Y，below = 更大的 Y。

**九格组合**：

| X＼Y | above | overlap | below |
|--------|-------|---------|-------|
| left | upper-left | left | lower-left |
| overlap | above | near | below |
| right | upper-right | right | lower-right |

### 判据优先级

1. **IoU 重叠** (>10%) → uncertain → LVLM
2. **边缘范围分类** → 两轴都 overlap → uncertain → LVLM
3. **角度交叉验证** — extents 方向与 angle 方向不一致 → uncertain → LVLM
4. **距离过近** (proximity < 0.3) 且边缘不清晰 → uncertain → LVLM
5. **扇区边界** (angle 在 ±5° 边界内) → uncertain → LVLM
6. 全部通过 → **certain** → 规则直接产出

### 方向冲突检测

全部客体判定完成后，检查是否有多个客体被判为相同方向。若有冲突（如两个都是 "right"），将所有冲突客体的 bbox 同框绘制，逐个调 LVLM 重判，标记 `method: "lvlm_conflict"`。

### spatial_relation.method 含义

| 值 | 含义 |
|------|------|
| `rule` | 规则确定，未调 LVLM |
| `lvlm` | 规则不确定，LVLM 判定 |
| `lvlm_conflict` | 方向冲突，LVLM 重判 |
| `lvlm_fallback_rule` | LVLM 调用但 JSON 解析失败，回落规则 |

---

## 模型回落机制

当主模型 (qwen-vl-plus) 返回的 attributes 包含 `"unknown"` 或 category 为 `"other"` 时：

1. 自动调用高级模型 (qwen3-vl-plus) 对同一目标重新描述
2. 高级模型成功 → 替换结果，正常输出到 `_completed.jsonl`
3. 高级模型也失败 → 保留原结果，输出到 `_unknown.jsonl`

---

## 配置说明

### model — 模型配置

```yaml
model:
  provider: "qwen"
  model_name: "qwen-vl-plus"
  api_key: "${QWEN_API_KEY}"
  endpoint: "https://dashscope.aliyuncs.com/compatible-mode/v1"
  max_tokens: 500
  temperature: 0.1
  timeout: 60
  max_retries: 3
  retry_delay: 2

  # 高级回落模型（检测到 unknown 属性时自动触发）
  advanced:
    model_name: "qwen3-vl-plus"
```

### pipeline — 空间关系参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `spatial.iou_threshold` | 0.1 | IoU 超过此值视为重叠 → uncertain |
| `spatial.boundary_tolerance` | 5.0 | 角度扇区边界 ±N° 内 → uncertain |
| `spatial.proximity_ratio` | 0.3 | 中心距/对角线 < 此值 → 距离过近检查 |

### pipeline — 速率控制

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `rate_limit.requests_per_minute` | 30 | API 每分钟最大请求数 |
| `rate_limit.delay_between_entries` | 1.0 | 每条数据之间的间隔（秒） |

---

## 使用指南

### 环境准备

```bash
conda activate ccUse
pip install pyyaml pillow requests
# 如果使用 OpenAI，额外安装: pip install openai
```

### 配置 API Key

```bash
export QWEN_API_KEY="your-dashscope-api-key"
```

### 验证配置

```bash
cd for_label_describe
python -m code.main -c config.yml --validate
```

### 运行流水线

```bash
python -m code.main -c config.yml
```

### 步骤回滚

```bash
# 将 completed 中第 3 条回滚到客体描述步骤
python -m code.main -c config.yml --rollback --entry-index 2 --step object_descriptions
# 重新运行
python -m code.main -c config.yml
```

### 可视化

```bash
# 生成全部
python -m visualize.draw_annotations -c config.yml

# 只生成前 5 张
python -m visualize.draw_annotations -c config.yml --limit 5

# 指定某条
python -m visualize.draw_annotations -c config.yml --entry "filename.jpg"
```

可视化图片布局：上方深色信息栏展示 caption、主体/客体描述、属性、空间关系及判定方法；下方为仅含红/蓝 bbox 的原始图像。

### 统计分析

```bash
python analyze_stats.py              # 查看最新统计报告
python analyze_stats.py --all        # 对比所有历史报告
python analyze_stats.py --last 5     # 对比最近 5 次
```

### 切换提示词语言

```yaml
paths:
  prompts_dir: "./prompts/chinese"
```

---

## 扩展指南

### 添加新模型供应商

1. 在 `code/models/` 下新建文件，继承 `BaseLVLMClient` 实现 `describe()` 和 `validate_connection()`
2. 在 `code/models/model_factory.py` 的 `create_model_client()` 中注册

### 自定义提示词

编辑 `prompts/` 目录下的 `.txt` 文件。使用 Python `string.Template` 语法（`${variable}`）。

### 调整速率限制

```yaml
pipeline:
  rate_limit:
    requests_per_minute: 60
    delay_between_entries: 0.5
```

---

## 常见问题

**Q: 图片找不到？**
流水线会先在 `image_dir/filename` 查找，找不到则递归搜索同名文件。

**Q: 如何只运行部分步骤？**
从 `config.yml` 的 `pipeline.enabled_steps` 中移除不需要的步骤。

**Q: 如何查看某条数据的处理状态？**
查看 `output/results/<dataset>_step_states.jsonl`，搜索对应 filename。

**Q: 空间关系是如何判断的？**
详见 [PIPELINE_FLOW.md](PIPELINE_FLOW.md) 第 7 章，包含完整的判据决策树和边缘范围比较法说明。
